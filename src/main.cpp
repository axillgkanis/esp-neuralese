#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <esp_idf_version.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "model_data.h"

#if ROBOT_ROLE == 1
  #define ROBOT_NAME "ROBOT_A"
#elif ROBOT_ROLE == 2
  #define ROBOT_NAME "ROBOT_B"
#else
  #error "ROBOT_ROLE must be 1 or 2"
#endif

#define MAGIC              0x54524941UL  
#define PROTOCOL_VERSION   13
#define WIFI_CHANNEL       1
#define TEST_INTERVAL_MS   2500UL
#define TIMEOUT_MS         1200UL
#define MAX_RETRIES        2
#define STATS_INTERVAL_MS  10000UL
#define RX_QUEUE_LENGTH    10
#define SELFTEST_TOLERANCE 1e-4f
#define OWN_COUNT          (static_cast<int>(sizeof(OWN_CLASSES)))

enum MsgType : std::uint8_t { MSG_QUERY = 1, MSG_RESPONSE = 2, MSG_NO_MATCH = 3 };

struct __attribute__((packed)) Message {
    std::uint32_t magic;
    std::uint8_t  version;
    std::uint8_t  type;
    std::uint8_t  classId;      
    std::uint16_t requestId;
    std::uint32_t bootId;      
    float         similarity;
    float         embedding[TRIAD_EMBEDDING];
};
static_assert(sizeof(Message) <= ESP_NOW_MAX_DATA_LEN, "Message exceeds ESP-NOW payload");

struct RxItem {
    std::uint8_t mac[6];
    Message      msg;
};

static const std::uint8_t BROADCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

static QueueHandle_t rxQueue;
static std::uint32_t bootId;
static std::uint16_t nextRequestId = 1;
static std::uint32_t testCounter = 0;

static struct {
    bool          active;
    std::uint16_t id;
    std::uint8_t  target;       
    std::uint8_t  retries;
    std::uint32_t firstSent;
    std::uint32_t lastSent;
    float         embedding[TRIAD_EMBEDDING];
} pending;

static struct {
    std::uint32_t localOk;
    std::uint32_t localWrong;
    std::uint32_t remoteOk;
    std::uint32_t remoteWrong;
    std::uint32_t noMatch;
    std::uint32_t timeouts;
    std::uint32_t rxDropped;    
    std::uint32_t replies;
    std::uint32_t rttSum;
} stats;

const char* className(std::uint8_t id) {
    if (id >= 1 && id <= TRIAD_CLASSES) {
        return CLASS_NAMES[id - 1];
    }
    return "NONE";
}

void encode(const float input[TRIAD_INPUTS], float out[TRIAD_EMBEDDING]) {
    float x[TRIAD_INPUTS];
    float h[TRIAD_HIDDEN];

    for (int i = 0; i < TRIAD_INPUTS; i++) {
        x[i] = (input[i] - INPUT_MEAN[i]) / INPUT_STD[i];
    }

    for (int j = 0; j < TRIAD_HIDDEN; j++) {
        float s = BIAS1[j];
        for (int i = 0; i < TRIAD_INPUTS; i++) {
            s += x[i] * W1[i][j];
        }
        h[j] = std::tanh(s);
    }

    float norm = 0.0f;
    for (int j = 0; j < TRIAD_EMBEDDING; j++) {
        float s = BIAS2[j];
        for (int i = 0; i < TRIAD_HIDDEN; i++) {
            s += h[i] * W2[i][j];
        }
        out[j] = std::tanh(s);
        norm += out[j] * out[j];
    }

    norm = std::fmax(std::sqrt(norm), 1e-8f);
    for (int j = 0; j < TRIAD_EMBEDDING; j++) {
        out[j] /= norm;
    }
}

std::uint8_t matchOwn(const float e[TRIAD_EMBEDDING], float &bestSim) {
    int best = 0;
    bestSim = -1.0f;

    for (int k = 0; k < OWN_COUNT; k++) {
        float s = 0.0f;
        for (int i = 0; i < TRIAD_EMBEDDING; i++) {
            s += e[i] * OWN_PROTOTYPES[k][i];
        }
        if (s > bestSim) {
            bestSim = s;
            best = k;
        }
    }

    if (bestSim >= OWN_THRESHOLDS[best]) {
        return OWN_CLASSES[best];
    }
    return 0;
}

bool selfTest() {
    float e[TRIAD_EMBEDDING];
    encode(SELFTEST_INPUT, e);

    float maxErr = 0.0f;
    for (int i = 0; i < TRIAD_EMBEDDING; i++) {
        maxErr = std::fmax(maxErr, std::fabs(e[i] - SELFTEST_EMBEDDING[i]));
    }

    bool pass = maxErr < SELFTEST_TOLERANCE;
    Serial.printf("[SELFTEST] encoder max error = %.2e -> %s\n", maxErr, pass ? "PASS" : "FAIL");
    return pass;
}

float gaussian() {
    float u1 = (esp_random() + 1.0f) / 4294967296.0f;
    float u2 = esp_random() / 4294967296.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * PI * u2);
}

void sampleClass(std::uint8_t classId, float x[TRIAD_INPUTS]) {
    for (int i = 0; i < TRIAD_INPUTS; i++) {
        float v = SYNTH_MEAN[classId - 1][i] + SYNTH_STD[classId - 1][i] * gaussian();
        x[i] = std::fmin(std::fmax(v, 0.0f), 1.0f);
    }
}

bool send(const std::uint8_t *mac, Message &m) {
    m.magic = MAGIC;
    m.version = PROTOCOL_VERSION;

    if (!esp_now_is_peer_exist(mac)) {
        esp_now_peer_info_t peer = {};
        std::memcpy(peer.peer_addr, mac, 6);
        peer.channel = WIFI_CHANNEL;
        peer.ifidx = WIFI_IF_STA;

        esp_err_t err = esp_now_add_peer(&peer);
        if (err != ESP_OK) {
            Serial.printf("[ESP-NOW] add peer failed: %d\n", static_cast<int>(err));
            return false;
        }
    }

    esp_err_t err = esp_now_send(mac, reinterpret_cast<const std::uint8_t *>(&m), sizeof(m));
    if (err != ESP_OK) {
        Serial.printf("[ESP-NOW] send failed: %d\n", static_cast<int>(err));
        return false;
    }
    return true;
}

void sendQuery() {
    Message m = {};
    m.type = MSG_QUERY;
    m.requestId = pending.id;
    m.bootId = bootId;
    std::memcpy(m.embedding, pending.embedding, sizeof(m.embedding));

    send(BROADCAST, m);
    pending.lastSent = millis();
}

static void enqueue(const std::uint8_t *mac, const std::uint8_t *data, int len) {
    if (len != static_cast<int>(sizeof(Message))) {
        return;
    }

    RxItem item;
    std::memcpy(item.mac, mac, 6);
    std::memcpy(&item.msg, data, sizeof(Message));

    if (xQueueSend(rxQueue, &item, 0) != pdTRUE) {
        stats.rxDropped++;
    }
}

#if ESP_IDF_VERSION_MAJOR >= 5
void onRecv(const esp_now_recv_info_t *info, const std::uint8_t *data, int len) {
    enqueue(info->src_addr, data, len);
}
#else
void onRecv(const std::uint8_t *mac, const std::uint8_t *data, int len) {
    enqueue(mac, data, len);
}
#endif

void answerQuery(const RxItem &item) {
    float e[TRIAD_EMBEDDING];
    std::memcpy(e, item.msg.embedding, sizeof(e));

    float sim;
    std::uint8_t found = matchOwn(e, sim);

    Message r = {};
    r.type = found ? MSG_RESPONSE : MSG_NO_MATCH;
    r.classId = found;
    r.similarity = sim;
    r.requestId = item.msg.requestId;
    r.bootId = item.msg.bootId;
    send(item.mac, r);

    Serial.printf("[%s] answered peer query: %s (sim=%.3f)\n",
                  ROBOT_NAME, found ? className(found) : "NO MATCH", sim);
}

void handleReply(const Message &m) {
    if (!pending.active || m.requestId != pending.id || m.bootId != bootId) {
        return;
    }

    pending.active = false;
    std::uint32_t rtt = millis() - pending.firstSent;
    stats.replies++;
    stats.rttSum += rtt;

    if (m.type == MSG_NO_MATCH) {
        stats.noMatch++;
        Serial.printf("[%s] REMOTE: no peer knows it (rtt=%lums)\n",
                      ROBOT_NAME, static_cast<unsigned long>(rtt));
        return;
    }

    bool ok = m.classId == pending.target;
    if (ok) {
        stats.remoteOk++;
    } else {
        stats.remoteWrong++;
    }

    Serial.printf("[%s] REMOTE %s: %s sim=%.3f rtt=%lums\n",
                  ROBOT_NAME, ok ? "OK" : "WRONG", className(m.classId),
                  m.similarity, static_cast<unsigned long>(rtt));
}

void processMessage(const RxItem &item) {
    if (item.msg.magic != MAGIC || item.msg.version != PROTOCOL_VERSION) {
        return;
    }

    if (item.msg.type == MSG_QUERY) {
        answerQuery(item);
    } else if (item.msg.type == MSG_RESPONSE || item.msg.type == MSG_NO_MATCH) {
        handleReply(item.msg);
    }
}

void runTest() {
    std::uint8_t target = testCounter++ % TRIAD_CLASSES + 1;

    float x[TRIAD_INPUTS];
    float e[TRIAD_EMBEDDING];
    float sim;
    sampleClass(target, x);
    encode(x, e);
    std::uint8_t local = matchOwn(e, sim);

    Serial.printf("\n[%s] TEST #%lu target=%s local_sim=%.3f\n",
                  ROBOT_NAME, static_cast<unsigned long>(testCounter), className(target), sim);

    if (local) {
        bool ok = local == target;
        if (ok) {
            stats.localOk++;
        } else {
            stats.localWrong++;
        }
        Serial.printf("[%s] LOCAL %s: %s\n", ROBOT_NAME, ok ? "OK" : "WRONG", className(local));
        return;
    }

    pending.active = true;
    pending.id = nextRequestId++;
    pending.target = target;
    pending.retries = 0;
    pending.firstSent = millis();
    std::memcpy(pending.embedding, e, sizeof(e));

    Serial.printf("[%s] unknown locally -> QUERY id=%u\n", ROBOT_NAME, pending.id);
    sendQuery();
}

void checkTimeout() {
    if (!pending.active || millis() - pending.lastSent < TIMEOUT_MS) {
        return;
    }

    if (pending.retries < MAX_RETRIES) {
        pending.retries++;
        Serial.printf("[%s] retry %u/%u\n", ROBOT_NAME, pending.retries, MAX_RETRIES);
        sendQuery();
    } else {
        pending.active = false;
        stats.timeouts++;
        Serial.printf("[%s] TIMEOUT id=%u, continuing alone\n", ROBOT_NAME, pending.id);
    }
}

void printStats() {
    std::uint32_t avgRtt = stats.replies ? stats.rttSum / stats.replies : 0;

    Serial.printf("\n[%s] STATS local ok/wrong=%lu/%lu  remote ok/wrong=%lu/%lu  "
                  "no_match=%lu  timeouts=%lu  rx_dropped=%lu  avg_rtt=%lums\n\n",
                  ROBOT_NAME,
                  static_cast<unsigned long>(stats.localOk),
                  static_cast<unsigned long>(stats.localWrong),
                  static_cast<unsigned long>(stats.remoteOk),
                  static_cast<unsigned long>(stats.remoteWrong),
                  static_cast<unsigned long>(stats.noMatch),
                  static_cast<unsigned long>(stats.timeouts),
                  static_cast<unsigned long>(stats.rxDropped),
                  static_cast<unsigned long>(avgRtt));
}

[[noreturn]] void halt(const char *reason) {
    Serial.printf("[ERROR] %s\n", reason);
    while (true) {
        delay(1000);
    }
}

void setup() {
    Serial.begin(115200);
    delay(1000);

    Serial.printf("\n=== TRIAD v1.3  %s ===\nOwn knowledge:", ROBOT_NAME);
    for (int k = 0; k < OWN_COUNT; k++) {
        Serial.printf(" %s", className(OWN_CLASSES[k]));
    }
    Serial.println();

    if (!selfTest()) {
        halt("model_data.h does not match the firmware encoder");
    }

    bootId = esp_random();

    rxQueue = xQueueCreate(RX_QUEUE_LENGTH, sizeof(RxItem));
    if (!rxQueue) {
        halt("RX queue allocation failed");
    }

    WiFi.mode(WIFI_STA);
    WiFi.disconnect();
    WiFi.setSleep(false);

    esp_err_t err = esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE);
    if (err != ESP_OK) {
        Serial.printf("[ERROR] set channel %d failed: %d\n", WIFI_CHANNEL, static_cast<int>(err));
        halt("WiFi channel");
    }

    if (esp_now_init() != ESP_OK) {
        halt("ESP-NOW init failed");
    }
    esp_now_register_recv_cb(onRecv);

    Serial.printf("[MAC] %s  [BOOT] %08lX\n",
                  WiFi.macAddress().c_str(), static_cast<unsigned long>(bootId));
}

void loop() {
    static std::uint32_t nextTest = millis() + 1500;
    static std::uint32_t nextStats = millis() + STATS_INTERVAL_MS;

    RxItem item;
    if (xQueueReceive(rxQueue, &item, pdMS_TO_TICKS(5)) == pdTRUE) {
        do {
            processMessage(item);
        } while (xQueueReceive(rxQueue, &item, 0) == pdTRUE);
    }

    checkTimeout();

    std::uint32_t now = millis();

    if (!pending.active && static_cast<std::int32_t>(now - nextTest) >= 0) {
        runTest();
        nextTest = now + TEST_INTERVAL_MS;
    }
    if (static_cast<std::int32_t>(now - nextStats) >= 0) {
        printStats();
        nextStats = now + STATS_INTERVAL_MS;
    }
}
