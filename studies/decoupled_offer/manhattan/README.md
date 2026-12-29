# Stage 2.5.5 · Manhattan 全天功能验收

## 在 Ubuntu 手动启动

```bash
cd /home/dch/Projects/FleetPy/decouple
bash studies/decoupled_offer/launch_manhattan.sh
```

入口创建 `stage255` 会话并进入汇总画面。按 `Ctrl+B`，松开后按 `D` 可退出画面，计算继续。返回时执行 `tmux attach -t stage255`。重复执行启动命令会连接同名活动会话。已结束的会话会改名保留，下一轮另建目录，不续写上次结果。

默认使用 `/home/dch/miniconda3/envs/fleetpy/bin/python` 和相邻的 `dev_chenhao_ml`。需要调整并发时，可在首次启动命令前加 `WORKERS=8`。也可用 `FLEETPY_PYTHON`、`ML_ROOT` 指定其他路径。默认并发 12 个场景，按预计计算量从大到小排队。通过 Python multiprocessing 的 spawn 方式为每个任务创建新进程。仿真与分析分两轮运行，每轮最多 12 个进程。单场景 AM 及数值库线程数设为 1。

每约 3 秒更新当前阶段的合计进度、批次与请求数、估计剩余时间及主机当地结束时间、CPU、1/5/15 分钟负载、内存、交换区和磁盘。仿真估时根据已完成的批次、请求、车队规模和待运行队列调整，早期估计可能随高峰需求变化。分析阶段取得完成样本后单独估时。FleetPy、求解器和 Python 输出均写入文件。

### 更换并发数并复用已完成场景

并发上限在启动时读取。确认上一轮已退出后，可在 Ubuntu 项目根目录执行以下命令。示例使用 30 个进程，实际并发还受剩余任务数限制。

```bash
previous=$(cat studies/decoupled_offer/results/stage255/full-latest.txt)
WORKERS=30 REUSE_FROM="$previous" bash studies/decoupled_offer/launch_manhattan.sh
```

新目录的 `reused.json` 记录上一轮路径和复用的场景。驱动核对输入清单、项目提交、Python、求解器及 Manhattan 模块哈希。只有写出成功标记 `simulation.json`、正式批次和请求数齐全、尾程清空且原始输出文件齐备的场景才会复制。中途停止的场景从头运行。所有场景统一重新分析，原目录保持不变。只设置 `WORKERS` 会在启动新一轮时从头运行整个设计。

| 启动参数 | 执行范围 | tmux 会话 |
|---|---|---|
| 无 | 检查全部输入，在 `smoke/` 跑短测，通过后跑 38 个全天场景并自动分析 | `stage255` |
| `--check` | 只检查输入和配置，检查求解器包能否导入，不求解 | `stage255-check` |
| `--smoke` | 11 月 12 日 00:00–00:15 的 10 种配置，包括全部 7 个配对，实际调用求解器并完成尾程及评价 | `stage255-smoke` |
| `--stress` | 同一窗口，20% 需求，12、24、48 车，等待 480 秒，绕行 40%，单独检查首拒和补插 | `stage255-stress` |

压力短测独立运行。两类短测均不计入 38 个正式场景。若自动短测有异常或检查失败，查看 `smoke/REPORT.md`。进入全天运行后，单场景异常保留原始文件，其他场景继续。

## 场景设计

使用 2018 年 11 月 11–18 日的 Manhattan 需求及 `Manhattan_2019_corrected` 路网。直接读取 ML 项目 `data/demand/Manhattan_2018/matched/Manhattan_2019_corrected/` 下 24 个已有的 `日期_sample_比例_1.csv` 文件。每个日期依次采用下表中的三组参数，共 24 个主场景。

| 档位 | 需求样本 | 四座车 | 首报最大等待 | 最大绕行比例 |
|---|---:|---:|---:|---:|
| 低需求 | 10% | 180 | 300 秒 | 30% |
| 中需求基准 | 20% | 350 | 480 秒 | 40% |
| 高需求参考 | 50% | 750 | 720 秒 | 60% |

另在 11 月 12 日周一和 17 日周六各添加 7 个对照。均从当天中需求基准出发，每次只改一个因素。

| 因素 | 变体 |
|---|---|
| 车队 | 250、500 车 |
| 等待 | 240、720 秒 |
| 绕行 | 20%、80% |
| 需求 | 10% 现有样本，保持 350 车、480 秒、40% |

全日接收区间为 [0, 86400) 秒，排除同节点 OD，按 Demand 向下对齐至 30 秒，AM 周期也是 30 秒。每个场景有 2,880 批，合计 109,440 批。最后一批之后仅推进已接任务。保留 FleetPy 原有尾程上限。场景请求数包含同日样本的多次使用。

输入来自 `ml_service_prediction_service_design_search/scenarios/` 的两份 `manhattan_20260729_*.csv` 及 `step00_const_man_static.yaml` 所对应的数据。每天的未锁车 750 车配置用作溯源。验收使用 [Stage 2 配置](../scenarios/constant_config_stage2.csv) 和 [本次参数](inputs.py)。8 天共用 `2018-11-12_mean_tt_factor.csv` 的固定旅行时间倍率 2.5152776437384685，路网矩阵维度为 4,411 × 4,411。预检核对节点、矩阵维度和抽样 OD，保存输入文件哈希与原配置差异。

原始 ML 场景的再平衡、分区、动态变化和 ML 采集关闭。使用 `distance_and_user_times_with_walk`、VOT 0.45833、固定费用 100、随机种子 0 和解锁车辆指派。默认四座车标称续航 10,000 km，不设置电量对照或充电策略。原生 SOC 仅留作核验。使用即时 BasicRequest，有效首报均接受。补插只放宽等待，保持绕行约束。按这些条件解释结果，不从三种主档位的差值推断某个单一参数的效果。

## 从结果定位问题

```bash
cd /home/dch/Projects/FleetPy/decouple
out=$(cat studies/decoupled_offer/results/stage255/full-latest.txt)
cat "$out/REPORT.md"
```

单独执行的预检、短测和压力短测分别读取 `check-latest.txt`、`smoke-latest.txt` 和 `stress-latest.txt`。每次运行保留新目录。

| 文件 | 用途 |
|---|---|
| `manifest.json`、`inputs.json`、`grid.csv` | 主机、Git 版本、脚本哈希、输入校验值、原始与生效参数、每批应到人数及场景清单 |
| `status.json`、`exit.json`、`driver.log` | 运行进度、退出状态及驱动日志。0 表示通过，1 表示运行异常，2 表示有待复核项 |
| `REPORT.md`、`summary.json`、`scenarios.csv` | 所有任务的判定及逐场景统计。汇总人数只计通过的任务，异常单列 |
| `comparisons.csv` | 仅在有配对时生成。双方都通过才计算变体减同日中需求基准的差值 |
| 场景下的 `initial.csv`、`offers.csv`、`batches.jsonl`、`end.json` | 初始车况、原始报价与覆盖方式、冻结及 AM 输入摘要、改派与补插顺序、尾程与未完成任务 |
| `standard/`、`service.csv`、`hourly.csv` | 原始乘客和车辆记录、原生评价、逐单首报与实际服务、逐小时准入和调度量 |
| `audit.json`、`issues.jsonl`、`violations.csv` | 检查结果、运行时前 200 条异常、离线核对明细。连续时间偏差与原生约束失败分开 |
| `failure.json`、`simulation.log`、`analysis.log` | 异常阶段、退出信息或调用栈、各阶段终端输出 |

[仿真观察器](simulation.py)在测试进程中调用原有仿真、Broker、Offer 和控制器。按批检查一次冻结、独立首报和一次乘客选择，核对正式登记、AM 新单集合、旧单承诺、按序补插、计划与实际路线的联合站序和节点。全量冻结校验比较报价前和 AM 输入，逐次试插的深度隔离测试保留在 [2.5.1–2.5.4](../validation/README.md)。

[离线分析](analysis.py)与[服务核对](service.py)从需求、初报、逐批和车辆文件重建服务。比较实际等待、乘车时间与原首报，误差方向为实际减首报。等待起点为对齐后的请求时刻。按最终承诺另算超限，单列补插后超过原等待窗口的数量。容量核对采用到站和离站时的人数。原生评价使用正式窗口，逐单核对包含尾程实际送达。

配对按请求 ID、对齐时刻和两个 OD 节点匹配。同规模对照要求初始车队文件一致，同需求对照要求请求集合相同。需求比例变化时仅就交集计算获得或失去服务的数量。等待和乘车时长差仅使用双方均送达的请求。结果用于排查业务流程，保留原始异常并先讨论原因。

## Manhattan repositioning phase one

Only the first phase is scheduled. The source grid remains unchanged. Select three
daily demand samples (10%, 20%, 50%) on 12, 15 and 17 November 2018. Use all nine
fleet sizes at each scale. Compare the joint constraints of 480 s and 40% with
600 s and 80%. All 162 designs by date use interruptible AlonsoMoraRepositioning
at 900 s intervals. The six controls turn it off using the same build and inputs.

- On 12 November, keep 480 s and 40% with 160, 320 and 800 vehicles for the three scales.
- For all three dates, use the 20% sample with 380 vehicles, 600 s and 80%.

Run from the repository root with a new absolute BASE directory. Use the installed
fleetpy-scenario-batch script directory as S and the project Python as P.

```bash
"$P" -B -m studies.decoupled_offer.manhattan.repo_phase1 "$BASE/prepared"
RUN="$BASE/mh168"
"$P" -B "$S/batch.py" prepare "$RUN" --host ubuntu --repo "$PWD" --workers 30 --max-workers 30 \
  --jobs "$BASE/prepared/jobs.jsonl" --adapter studies/decoupled_offer/manhattan/repo_adapter.py
"$P" -B "$RUN/batch.py" start "$RUN"
"$P" -B "$RUN/batch.py" wait "$RUN" &&
  "$P" -B -m studies.decoupled_offer.manhattan.repo_summary "$BASE"
```

The phase-one jobs are in the top-level prepared/jobs.jsonl. Use separate output
roots for smoke checks. summary/daily.csv, pairs.csv, designs.csv and REPORT.md are
published together after verification. Paired phase timings include nested calls.
Compare ON minus OFF within a pair. Only these twelve runs have phase profiling.
Step timings include collection. AM solver timeouts exclude tree construction limits.
Use per-day service and utilization to form a frontier within each scale, with no
external targets. Inspect passenger time, offer errors, cost and stability across
dates before narrowing the next phase. The two policies vary both limits together.
No second phase is triggered automatically.

## Manhattan service-constraint comparison (phase two)

Use the same code, inputs and launcher adapter. FIRST is the absolute parent of
the completed mh168 directory. SECOND is a fresh absolute batch directory.
The new cases use 20% demand, 320, 350 or 380 vehicles and the original three days.
All 18 use a 600-second initial wait limit, either 40% or 60% maximum relative
detour and interruptible AlonsoMoraRepositioning every 900 seconds.

```bash
"$P" -B "$FIRST/mh168/batch.py" wait "$FIRST/mh168" &&
  "$P" -B -m studies.decoupled_offer.manhattan.repo_phase2 "$FIRST" "$SECOND/prepared"
RUN="$SECOND/mh18"
"$P" -B "$S/batch.py" prepare "$RUN" --host ubuntu --repo "$PWD" --workers 18 --max-workers 18 \
  --jobs "$SECOND/prepared/jobs.jsonl" --adapter studies/decoupled_offer/manhattan/repo_adapter.py
"$P" -B "$RUN/batch.py" start "$RUN"
"$P" -B "$RUN/batch.py" wait "$RUN" &&
  "$P" -B -m studies.decoupled_offer.manhattan.repo_phase2_analysis "$FIRST" "$SECOND"
```

The analysis verifies each result and matches phase-one ON cases at 480/40
and 600/80. Each fleet and day forms one four-policy block. All combinations
are reported as alternative minus base, with effects on customers served in both
runs (matched) and customers served in all four (common_four). Count columns
sum over dates. Means weight each day equally. In summary/designs.csv, frontier
is relative to this 12-design panel only. The policy label uses minutes and
percent, while the wait input is in seconds. Daily timing includes output and
verification. Worker count and the original OFF/ON profiling flag differ across
runs, so timing changes are descriptive. No cross-scale jobs are generated.

## Manhattan cross-scale detour comparison (phase three)

Use FIRST and SECOND above and an unused absolute directory THIRD. This adds
only 10% demand with 175 or 190 vehicles and 50% demand with 750 or 800
vehicles, on the same three dates. All 12 runs use 600 seconds, 60% detour
and the phase-two repositioning settings. No existing results are overwritten.

```bash
"$P" -B "$FIRST/mh168/batch.py" wait "$FIRST/mh168" &&
  "$P" -B "$SECOND/mh18/batch.py" wait "$SECOND/mh18" &&
  "$P" -B -m studies.decoupled_offer.manhattan.repo_phase3 "$FIRST" "$THIRD/prepared"
RUN="$THIRD/mh12"
"$P" -B "$S/batch.py" prepare "$RUN" --host ubuntu --repo "$PWD" --workers 12 --max-workers 12 \
  --jobs "$THIRD/prepared/jobs.jsonl" --adapter studies/decoupled_offer/manhattan/repo_adapter.py
"$P" -B "$RUN/batch.py" start "$RUN"
"$P" -B "$RUN/batch.py" wait "$RUN" &&
  "$P" -B -m studies.decoupled_offer.manhattan.repo_phase3_analysis "$FIRST" "$SECOND" "$THIRD"
```

The summary rechecks all 198 runs. Daily rows include six OFF controls,
while designs contains only the 64 ON configurations. Eligible means at least
95% mean service, 90% service on the worst day and 65% mean utilization.
The panel and hourly tables cover only the 14 directly matched designs.
Pairs hold date, demand sample and fleet constant. Contrasts report 10/60
minus 10/80, the reverse of the final adjacent change in phase two. Matched
time and MAE changes are restricted to requests served by both configurations.
Counts sum over dates, except delta_completed, which is a mean daily change.
Use timings for resource planning only. Concurrency and profiling coverage
differ across phases and solver time limits remain enabled.

### Selected study cases

The fixed selection in ../scenarios/manhattan_repo_final.csv lists nine
existing ON runs. It is an index with the original case and request hashes,
not an additional queue. Use 20% demand and 350 vehicles for the primary
setting, 10% and 190 for the smaller scale, and 50% and 750 for the larger
scale. All use 600 seconds and 60% detour. The three filters above apply to
equal-day means and the minimum daily service rate. Within the tested 10/60
fleets only one configuration per demand level passes all three filters.
The 50% case passes narrowly (95.036% daily mean, 94.604% pooled service).
At that scale 800 vehicles with the same rules give 96.136% pooled service
but 64.197% mean utilization. With 750 vehicles, 10/80 gives 95.576% pooled
service and 66.214% mean utilization at a higher common-rider time cost.

The waiting limit is a regular planning parameter. The existing insertion
fallback can relax it. Measure the actual tail separately. Reuse an entire
date on one side of any training/evaluation split across all demand scales,
as demand samples on the same day overlap. The three dates informed case
selection and are unsuitable as an independent final test of generalization.
