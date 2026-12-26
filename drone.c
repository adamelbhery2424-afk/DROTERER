// drone.c  —  gcc drone.c -o drone -lm
// بيطبع سطر JSON كل نص ثانية، وبيقرا أوامر من الـ stdin: motor / batt / rth
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <sys/select.h>

#define NUM_MOTORS      4
#define DT              0.5f
#define RPM_NOMINAL     5200.0f
#define RPM_MIN_OK      3500.0f
#define MOTOR_TEMP_MAX  75.0f
#define BATT_LOW        20.0f
#define RTH_SPEED       5.0f
#define LAND_SPEED      3.0f

// إعدادات متحكم PID للميل (بالدرجات)
#define KP 8.0f
#define KI 1.0f
#define KD 4.5f
#define U_MAX 300.0f        // أقصى تسارع زاوي تقدر المواتير تعمله
#define WIND_TORQUE 12.0f   // قوة الرياح المستمرة بعد الاضطراب
#define FAULT_TORQUE 70.0f  // عزم الميل الناتج لما موتور يفقد قوته بالكامل

typedef enum { IDLE, FLY, RTH, LAND, DONE } Mode;
typedef struct {
    float x, y, alt, speed, battery;
    float roll, pitch, roll_rate, pitch_rate, i_roll, i_pitch, wind_left;
    int recovering;
    float f_rpm[NUM_MOTORS], f_temp[NUM_MOTORS], f_vibe[NUM_MOTORS];  // معاملات عطل كل موتور
    float esc_time; int esc_motor, esc_kind;                          // تفاقم مشكلة بسيطة
    float rpm[NUM_MOTORS], temp[NUM_MOTORS];
    Mode mode;
} Drone;

static const char *MODE_NAMES[] = {"IDLE", "FLY", "RTH", "LAND", "DONE"};
static int stdin_open = 1;
static int pid_on = 1;
static float sim_t = 0;   // الزمن الحالي للمحاكاة بالثواني
static int external_ai = 0;   // لو 1: الكشف عن عطل المواتير بيتم من برّه (الـ CNN)

static void event(const char *msg, const char *level) {
    printf("{\"event\":\"%s\",\"level\":\"%s\"}\n", msg, level);
    fflush(stdout);
}

int detect_motor_fault(const Drone *d) {          // هنا هيتحط موديل الـ CNN بعدين
    for (int i = 0; i < NUM_MOTORS; i++)
        if (d->rpm[i] < RPM_MIN_OK || d->temp[i] > MOTOR_TEMP_MAX) return i;
    return -1;
}

void failsafe_check(Drone *d) {
    if (d->mode != FLY) return;
    int bad = external_ai ? -1 : detect_motor_fault(d);
    if (bad >= 0) {
        char m[96]; snprintf(m, sizeof m, "اكتشاف عطل في الموتور M%d: رجوع تلقائي", bad + 1);
        event(m, "e"); d->mode = RTH;
    } else if (d->battery < BATT_LOW) {
        event("البطارية ضعيفة: رجوع تلقائي", "w"); d->mode = RTH;
    }
}

// ---------- العوائق وتجنبها ----------
#define MAX_OBS 8
typedef struct { float x, y, r; } Obstacle;
static Obstacle obs[MAX_OBS];
static int n_obs = 0;
static int side[MAX_OBS];      // الجهة اللي اخترناها للف حوالين كل عائق (+1 أو -1)

static void init_obstacles(void) {
    Obstacle fixed[] = {{8, 14, 4}, {-9, 26, 5}, {4, 38, 4.5f}};
    n_obs = 3;
    for (int i = 0; i < n_obs; i++) obs[i] = fixed[i];
}

// بيعدّل اتجاه السرعة (vx, vy) عشان يلف حوالين العوائق القريبة
static void avoid(const Drone *d, float *vx, float *vy) {
    float sp = hypotf(*vx, *vy);
    if (sp < 0.01f) return;
    float gx = *vx / sp, gy = *vy / sp;                    // اتجاه الهدف
    for (int i = 0; i < n_obs; i++) {
        float dx = d->x - obs[i].x, dy = d->y - obs[i].y;
        float dist = fmaxf(hypotf(dx, dy), 0.1f);
        float safe = obs[i].r + 2.5f, infl = obs[i].r + 10.0f;
        if (dist >= infl) { side[i] = 0; continue; }
        float nx = dx / dist, ny = dy / dist, tx = -ny, ty = nx;   // بعيد عن العائق + المماس
        if (side[i] == 0) side[i] = (tx * gx + ty * gy >= 0) ? 1 : -1;
        tx *= side[i]; ty *= side[i];
        float w = fminf((infl - dist) / (infl - safe), 1.0f);      // كل ما قرّب، التجنب أقوى
        float ax = gx * (1 - w) + (tx * 0.8f + nx * 0.6f) * w;
        float ay = gy * (1 - w) + (ty * 0.8f + ny * 0.6f) * w;
        float an = hypotf(ax, ay);
        if (an < 0.05f) { ax = tx; ay = ty; an = 1; }
        gx = ax / an; gy = ay / an;
    }
    *vx = gx * sp; *vy = gy * sp;
}

// حماية أخيرة: لو الدرون دخل جوه عائق نخرجه لحافته
static void push_out(Drone *d) {
    for (int i = 0; i < n_obs; i++) {
        float dx = d->x - obs[i].x, dy = d->y - obs[i].y, dist = hypotf(dx, dy);
        if (dist < obs[i].r + 1.0f && dist > 0.01f) {
            d->x = obs[i].x + dx / dist * (obs[i].r + 1.0f);
            d->y = obs[i].y + dy / dist * (obs[i].r + 1.0f);
        }
    }
}

// ---------- تخطيط مسار الرجوع بخوارزمية A* ----------
#define GW 140
#define GH 120
#define GN (GW * GH)
#define GX0 (-70)
#define GY0 (-30)
#define INFLATE 2.5f           // هامش أمان حوالين العائق (متر)
static unsigned char g_block[GN], g_state[GN];
static float g_cost[GN];
static int g_parent[GN], g_open[GN];
static float plan_x[GN / 4], plan_y[GN / 4];
static int plan_n = 0;

static int cell_of(float x, float y) {
    int ix = (int)floorf(x - GX0), iy = (int)floorf(y - GY0);
    if (ix < 0) ix = 0;
    if (ix >= GW) ix = GW - 1;
    if (iy < 0) iy = 0;
    if (iy >= GH) iy = GH - 1;
    return iy * GW + ix;
}

static int plan_path(float sx, float sy) {
    for (int iy = 0; iy < GH; iy++) for (int ix = 0; ix < GW; ix++) {
        float cx = GX0 + ix + 0.5f, cy = GY0 + iy + 0.5f; int b = 0;
        for (int k = 0; k < n_obs; k++)
            if (hypotf(cx - obs[k].x, cy - obs[k].y) < obs[k].r + INFLATE) { b = 1; break; }
        g_block[iy * GW + ix] = b; g_state[iy * GW + ix] = 0;
    }
    int start = cell_of(sx, sy), goal = cell_of(0, 0);
    g_block[start] = 0; g_block[goal] = 0;
    int nopen = 0, found = 0, gx = goal % GW, gy = goal / GW;
    g_cost[start] = 0; g_parent[start] = -1; g_state[start] = 1; g_open[nopen++] = start;
    while (nopen > 0) {
        int bi = 0; float bf = 1e9f;
        for (int i = 0; i < nopen; i++) {
            int c = g_open[i]; float f = g_cost[c] + hypotf(c % GW - gx, c / GW - gy);
            if (f < bf) { bf = f; bi = i; }
        }
        int cur = g_open[bi]; g_open[bi] = g_open[--nopen];
        if (cur == goal) { found = 1; break; }
        g_state[cur] = 2;
        int cx = cur % GW, cy = cur / GW;
        for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            int nx = cx + dx, ny = cy + dy;
            if (nx < 0 || nx >= GW || ny < 0 || ny >= GH) continue;
            int n = ny * GW + nx;
            if (g_block[n] || g_state[n] == 2) continue;
            float ng = g_cost[cur] + ((dx && dy) ? 1.414f : 1.0f);
            if (g_state[n] == 0) { g_state[n] = 1; g_open[nopen++] = n; }
            else if (ng >= g_cost[n]) continue;
            g_cost[n] = ng; g_parent[n] = cur;
        }
    }
    if (!found) return 0;
    int len = 0;
    for (int c = goal; c != -1; c = g_parent[c]) len++;
    if (len > GN / 4) return 0;
    plan_n = len;
    int i = len - 1;
    for (int c = goal; c != -1; c = g_parent[c], i--) { plan_x[i] = GX0 + c % GW + 0.5f; plan_y[i] = GY0 + c / GW + 0.5f; }
    return 1;
}

// هل الخط المستقيم بين نقطتين خالي من العوائق؟
static int clear_line(float x0, float y0, float x1, float y1) {
    float L = hypotf(x1 - x0, y1 - y0); int n = (int)(L / 0.5f) + 1;
    for (int s = 0; s <= n; s++) {
        float px = x0 + (x1 - x0) * s / n, py = y0 + (y1 - y0) * s / n;
        for (int k = 0; k < n_obs; k++)
            if (hypotf(px - obs[k].x, py - obs[k].y) < obs[k].r + 1.5f) return 0;
    }
    return 1;
}

// سرعة الرجوع: مباشرة لو الطريق فاضي، وإلا ناحية أبعد نقطة نشوفها من المسار المخطط
static void rth_velocity(Drone *d, float *vx, float *vy, float speed) {
    static int detour = 0;
    float dist = fmaxf(hypotf(d->x, d->y), 0.01f);
    plan_n = 0;
    if (clear_line(d->x, d->y, 0, 0)) {
        detour = 0;
        *vx = -d->x / dist * speed; *vy = -d->y / dist * speed;
        return;
    }
    if (!detour) { detour = 1; event("الطريق المباشر مسدود بعائق: الدرون بيخطط مسار بديل (A*)", "w"); }
    float tx = -d->x, ty = -d->y;
    if (plan_path(d->x, d->y) && plan_n >= 2) {
        int j = plan_n - 1;
        while (j > 1 && !clear_line(d->x, d->y, plan_x[j], plan_y[j])) j--;
        tx = plan_x[j] - d->x; ty = plan_y[j] - d->y;
    } else {
        plan_n = 0;
    }
    float tl = fmaxf(hypotf(tx, ty), 0.01f);
    *vx = tx / tl * speed; *vy = ty / tl * speed;
}

void update_motion(Drone *d, float t) {
    switch (d->mode) {
    case FLY:
        d->alt += (30.0f - d->alt) * 0.15f;
        d->speed = 6.0f;
        { float vx = cosf(t * 0.18f) * d->speed, vy = sinf(t * 0.12f) * d->speed;
          avoid(d, &vx, &vy); d->x += vx * DT; d->y += vy * DT; }
        break;
    case RTH: {
        float dist = hypotf(d->x, d->y);
        if (dist > 2.0f) {
            d->speed = fminf(RTH_SPEED, dist / DT);
            float vx, vy;
            rth_velocity(d, &vx, &vy, d->speed);
            d->x += vx * DT; d->y += vy * DT;
        } else {
            d->x = d->y = d->speed = 0; d->mode = LAND;
            event("وصل فوق نقطة البداية، بدء الهبوط", "w");
        }
        break; }
    case LAND:
        d->speed = 0; d->alt -= LAND_SPEED * DT;
        if (d->alt <= 0) {
            d->alt = 0;
            for (int i = 0; i < NUM_MOTORS; i++) d->rpm[i] = 0;
            d->mode = DONE; event("تم الهبوط بنجاح", "o");
        }
        break;
    default: break;
    }
    push_out(d);
}

static float frand(float a, float b) { return a + (b - a) * (rand() / (float)RAND_MAX); }

// بيظبط معاملات العطل لموتور واحد. kind: 0 هبوط RPM، 1 سخونة، 2 اهتزاز. severe: 1 خطير، 0 بسيط
static void set_fault(Drone *d, int m, int kind, int severe) {
    d->f_rpm[m] = 1.0f; d->f_temp[m] = 45.0f; d->f_vibe[m] = 0;
    if (kind == 0) d->f_rpm[m] = severe ? frand(0.30f, 0.70f) : frand(0.86f, 0.96f);
    else if (kind == 1) {
        d->f_temp[m] = 45.0f + (severe ? frand(25, 50) : frand(8, 20));
        if (severe) d->f_rpm[m] = frand(0.85f, 1.0f);
    } else d->f_vibe[m] = severe ? frand(250, 600) : frand(50, 130);
}

static const char *KIND_NAMES[] = {"هبوط في سرعة الموتور", "ارتفاع في حرارة الموتور", "اهتزاز في الموتور"};

// مشكلة عشوائية: موتور ونوع ودرجة عشوائيين، وبعض البسيط بيتفاقم بعد كام ثانية
static void inject_random_fault(Drone *d) {
    int m = rand() % NUM_MOTORS, kind = rand() % 3, severe = rand() % 2;
    set_fault(d, m, kind, severe);
    char msg[200];
    snprintf(msg, sizeof msg, "حقن مشكلة عشوائية (للمقارنة): %s في M%d، درجتها %s",
             KIND_NAMES[kind], m + 1, severe ? "خطيرة" : "بسيطة");
    event(msg, severe ? "e" : "w");
    d->esc_time = 0;
    if (!severe && rand() % 100 < 35) {
        d->esc_time = sim_t + frand(8, 14); d->esc_motor = m; d->esc_kind = kind;
    }
}

// عائق مفاجئ على الخط المستقيم بين الدرون ونقطة البداية
static void add_obstacle_on_return_path(Drone *d) {
    float dist = hypotf(d->x, d->y);
    if (dist < 14 || n_obs >= MAX_OBS) { event("الدرون قريب من نقطة البداية، مفيش مكان لعائق جديد", "w"); return; }
    float f = frand(0.4f, 0.6f);
    obs[n_obs].x = d->x * (1 - f); obs[n_obs].y = d->y * (1 - f); obs[n_obs].r = frand(3, 4.5f);
    n_obs++;
    event("ظهر عائق جديد في طريق الرجوع", "w");
}

void update_hardware_sim(Drone *d) {
    d->battery -= (d->mode == FLY) ? 0.12f : 0.09f;
    if (d->battery < 0) d->battery = 0;
    if (d->esc_time > 0 && sim_t >= d->esc_time) {
        set_fault(d, d->esc_motor, d->esc_kind, 1);
        char msg[120];
        snprintf(msg, sizeof msg, "تفاقمت المشكلة في M%d وبقت خطيرة", d->esc_motor + 1);
        event(msg, "e");
        d->esc_time = 0;
    }
    for (int i = 0; i < NUM_MOTORS && d->mode != DONE; i++) {
        float noise = (rand() % 61) - 30;
        if (d->f_vibe[i] > 0) noise += d->f_vibe[i] * 1.7f * frand(-1, 1);
        d->rpm[i]  += (RPM_NOMINAL * d->f_rpm[i] - d->rpm[i]) * 0.3f + noise;
        d->temp[i] += (d->f_temp[i] - d->temp[i]) * 0.04f;
    }
}

static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// ---------- الميل + متحكم PID (بيشتغل 50 مرة كل نص ثانية) ----------
void update_attitude(Drone *d) {
    if (d->mode == IDLE || d->mode == DONE) return;
    const float h = 0.01f;
    int steps = (int)(DT / h);

    // عزم الميل الناتج عن ضعف الموتور (الرفع يتناسب مع RPM تربيع)
    // M1 أمامي-يمين، M2 خلفي-يسار، M3 أمامي-يسار، M4 خلفي-يمين
    static const float pos_roll[NUM_MOTORS]  = { 1, -1, -1,  1};
    static const float pos_pitch[NUM_MOTORS] = {-1,  1, -1,  1};
    float fr = 0, fp = 0, dmax = 0;
    for (int i = 0; i < NUM_MOTORS; i++) {
        float r = d->rpm[i] / RPM_NOMINAL;
        float def = 1.0f - r * r;
        if (def < 0) def = 0;
        fr += def * pos_roll[i];
        fp += def * pos_pitch[i];
        if (def > dmax) dmax = def;
    }
    fr *= FAULT_TORQUE; fp *= FAULT_TORQUE;
    float u_max = U_MAX * (1.0f - 0.6f * dmax);   // قدرة التصحيح بتقل مع موتور ضعيف
    static int announced = 0;
    if (!announced && dmax > 0.3f) {
        announced = 1;
        event(pid_on ? "ضعف الموتور بيعمل عزم ميل: الـ PID بيعوّض"
                     : "ضعف الموتور بيعمل عزم ميل والـ PID متوقف", "w");
    }
    for (int k = 0; k < steps; k++) {
        float wind = d->wind_left > 0 ? WIND_TORQUE : 0;
        float u_r = 0, u_p = 0;
        if (pid_on) {
            d->i_roll  = clampf(d->i_roll  + d->roll  * h, -30, 30);   // منع تراكم التكامل
            d->i_pitch = clampf(d->i_pitch + d->pitch * h, -30, 30);
            u_r = clampf(-(KP * d->roll  + KI * d->i_roll  + KD * d->roll_rate),  -u_max, u_max);
            u_p = clampf(-(KP * d->pitch + KI * d->i_pitch + KD * d->pitch_rate), -u_max, u_max);
        }
        d->roll_rate  += (u_r + wind + fr - 0.2f * d->roll_rate)  * h;
        d->pitch_rate += (u_p + wind * 0.5f + fp - 0.2f * d->pitch_rate) * h;
        d->roll  += d->roll_rate  * h;
        d->pitch += d->pitch_rate * h;
    }
    if (d->wind_left > 0) d->wind_left -= DT;

    float tilt = fmaxf(fabsf(d->roll), fabsf(d->pitch));
    if (tilt > 60.0f) {
        event("فقد السيطرة: الدرون انقلب وسقط", "e");
        d->alt = 0; d->speed = 0;
        for (int i = 0; i < NUM_MOTORS; i++) d->rpm[i] = 0;
        d->mode = DONE;
    } else if (d->recovering && d->wind_left <= 0 && tilt < 1.0f) {
        event("الـ PID ثبّت الدرون: الميل رجع تحت 1 درجة", "o");
        d->recovering = 0;
    }
}

// بيستنى نص ثانية، ولو وصل أمر بيتنفذ
void wait_and_read_command(Drone *d) {
    if (!stdin_open) { usleep(500000); return; }
    fd_set fds; FD_ZERO(&fds); FD_SET(0, &fds);
    struct timeval tv = {0, 500000};
    if (select(1, &fds, NULL, NULL, &tv) > 0) {
        char line[64];
        if (!fgets(line, sizeof line, stdin)) { stdin_open = 0; return; }
        if (!strncmp(line, "motor", 5) && d->mode == FLY) {
            d->f_rpm[2] = 1800.0f / RPM_NOMINAL; d->f_temp[2] = 85.0f; event("عطل في الموتور M3: انخفاض RPM وارتفاع حرارة", "e");
        } else if (!strncmp(line, "batt", 4) && d->mode == FLY) {
            d->battery = 19; event("البطارية نزلت بشكل مفاجئ", "w");
        } else if (!strncmp(line, "rth", 3) && d->mode == FLY) {
            d->mode = RTH; event("أمر رجوع للنقطة الأولى", "w");
        } else if (!strncmp(line, "gust", 4) && d->mode != IDLE && d->mode != DONE) {
            d->roll_rate += 80; d->pitch_rate -= 50; d->wind_left = 3; d->recovering = 1;
            event("رياح قوية: اضطراب مفاجئ", "w");
        } else if (!strncmp(line, "obs", 3) && d->mode != IDLE && d->mode != DONE) {
            add_obstacle_on_return_path(d);
        } else if (!strncmp(line, "random", 6) && d->mode == FLY) {
            inject_random_fault(d);
        } else if (!strncmp(line, "pid", 3)) {
            pid_on = !pid_on;
            event(pid_on ? "تشغيل متحكم PID" : "إيقاف PID: الدرون من غير تثبيت", "w");
        }
    }
}

void print_telemetry(const Drone *d, float t) {
    printf("{\"t\":%.1f,\"mode\":\"%s\",\"x\":%.1f,\"y\":%.1f,\"alt\":%.1f,\"speed\":%.1f,"
           "\"battery\":%.1f,\"rpm\":[%.0f,%.0f,%.0f,%.0f],\"temp\":[%.0f,%.0f,%.0f,%.0f],\"roll\":%.1f,\"pitch\":%.1f,\"pid\":%d,\"obs\":[",
           t, MODE_NAMES[d->mode], d->x, d->y, d->alt, d->speed, d->battery,
           d->rpm[0], d->rpm[1], d->rpm[2], d->rpm[3],
           d->temp[0], d->temp[1], d->temp[2], d->temp[3], d->roll, d->pitch, pid_on);
    for (int i = 0; i < n_obs; i++) printf("%s[%.1f,%.1f,%.1f]", i ? "," : "", obs[i].x, obs[i].y, obs[i].r);
    printf("],\"plan\":[");
    for (int i = 0, c = 0; i < plan_n; i++)
        if (i % 3 == 0 || i == plan_n - 1) printf("%s[%.1f,%.1f]", c++ ? "," : "", plan_x[i], plan_y[i]);
    printf("]}\n");
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--external")) external_ai = 1;
    srand((unsigned)time(NULL));
    init_obstacles();
    Drone d = { .battery = 100, .mode = FLY };
    for (int i = 0; i < NUM_MOTORS; i++) { d.rpm[i] = RPM_NOMINAL; d.temp[i] = 40; d.f_rpm[i] = 1.0f; d.f_temp[i] = 45.0f; }
    event(external_ai ? "إقلاع (كشف الأعطال بواسطة الـ CNN)" : "إقلاع", "o");
    for (float t = 0; d.mode != DONE && t < 900; t += DT) {
        sim_t = t;
        wait_and_read_command(&d);
        update_hardware_sim(&d);
        failsafe_check(&d);
        update_motion(&d, t);
        update_attitude(&d);
        print_telemetry(&d, t);
    }
    return 0;
}
