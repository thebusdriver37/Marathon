# AiGuy CPU fan configuration

Updated on December 4, 2026 (replacing the initial November 14, 2026 10-row curve) to lower baseline noise and smooth out step changes on the Dynatron A38. The configuration uses a 24-row temperature-based curve stored directly in the motherboard's BMC. No browser, script, or agent needs to remain running.

## Hardware and access

- Host: AiGuy
- Motherboard: ASRock Rack ROMED8-2T
- CPU: AMD EPYC 7402 (180 W TDP, 95°C Tjmax)
- Cooler: Dynatron A38 (280 W rated, 20% = ~2,300 RPM / 25.8 dBA to 100% = ~11,000 RPM / 59.8 dBA), connected to FAN2
- BMC firmware: 2.08.00; BIOS: P4.10
- Dashboard: https://192.168.1.86/ on the local network
- Settings location: **Settings → FAN Settings**

Safari on the MacBook could reach the dashboard. Chrome automation needed a temporary SSH tunnel through AiGuy. If needed again, run on the MacBook:

```bash
ssh -N -L 127.0.0.1:18443:192.168.1.86:443 aiguy
```

Then open https://127.0.0.1:18443/ while that SSH command remains running. This tunnel is only for dashboard access; fan control does not depend on it. No credentials are stored in these notes.

## Saved settings

**Open Loop Control Table → Table 1 → Customized Setting (all 24 rows populated):**

| Row | CPU temperature °C | Fan duty % |
|---|---:|---:|
| 1 | 30 | 20 |
| 2 | 35 | 21 |
| 3 | 40 | 22 |
| 4 | 45 | 23 |
| 5 | 48 | 24 |
| 6 | 51 | 25 |
| 7 | 54 | 27 |
| 8 | 56 | 29 |
| 9 | 58 | 31 |
| 10 | 60 | 33 |
| 11 | 62 | 35 |
| 12 | 64 | 37 |
| 13 | 66 | 39 |
| 14 | 68 | 42 |
| 15 | 70 | 46 |
| 16 | 72 | 50 |
| 17 | 74 | 55 |
| 18 | 76 | 60 |
| 19 | 78 | 66 |
| 20 | 80 | 72 |
| 21 | 82 | 79 |
| 22 | 84 | 86 |
| 23 | 86 | 93 |
| 24 | 88 | 100 |

**Temperature Sensor and Corresponding Fan Table → CPU Temp → Customized Setting:**

- Sensor: CPU Temp, sensor number 48
- Open-loop table: Table 1
- Closed-loop table: Disable
- Selected fan: FAN2 only
- Click **Set**.

**FAN Mode:** set FAN2 to **Customized** (`mode2 = 2`), then **Save control mode**. Other fan headers remain **Default**. Manual duty settings are unused.

## Important firmware behavior

Both temperatures (`0-120°C`) and duty percentages (`20-100%`) must **strictly increase** between populated rows across all 24 slots. Equal adjacent percentages or duties below 20% (`0x14`) are rejected by firmware 2.08 even though the web form allows them. The error was HTTP 500, code 1008, `Set duty cycle Error`; native firmware validation returns IPMI completion code `0xcc` for non-increasing entries. A failed save can leave temperatures written without the duties, so always reload and verify both columns before activating a custom table.

The attempted closed-loop configuration on Nov 14 ran FAN2 at approximately 10,700–10,800 RPM despite a CPU temperature of 37–42°C. It was reverted and its custom table cleared. The working configuration uses open-loop control only.

## Verification and persistence

- **Before (Nov 14 10-row curve, 35% floor, 10-15% jumps from 55-80°C):** FAN2 ran at **5,500 RPM at 58°C** (and ramped to 70% / ~7,600 RPM at 70°C, 100% at 80°C).
- **After (Dec 4 24-row curve, 20% floor, 2-3% steps up to 88°C):**
  - Immediate drop from **5,500 RPM -> 3,200-3,400 RPM at 57-59°C** (and 3,600 RPM at 60°C).
  - **45-second 16-worker CPU stress test** (run on top of an active 8-core ChartSmash job and 150 W load on GPU 3): smoothly ramped 3,400 -> 4,000 -> 4,200 -> 4,600 -> 4,900 RPM peak, stabilizing at **69-70°C and 4,600-4,700 RPM** (25°C below the 95°C limit, and still quieter than the old curve was at 58°C).
  - **Cooldown:** smoothly glided back to **3,600-3,800 RPM at 61-62°C** within 23 seconds.

All 24 temperatures and 24 duty percentages were read back verbatim from the BMC (`getfanopenloopcontroltable`) and confirmed active (`mode2 = 2`). Settings are stored in BMC EEPROM and survive normal restarts and power cycles. Firmware updates or factory resets may reset the configuration.

## Rollback

Open **Settings → FAN Settings → FAN Mode**, select **Default for FAN2**, and click **Save control mode**. This restores the factory automatic fan behavior.

## Evidence

Detailed results and firmware validation evidence are on AiGuy in `/home/deforest/.local/state/a38-fan-tuning/`:
- `result-20261204.json` (24-row curve, baseline, 45s load test, and cooldown readings)
- `result-20261114.json` (original 10-row curve and Nov 14 measurements)
- `firmware-validation-evidence.json` (decompiled BMC validation rules)
