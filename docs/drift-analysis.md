# v0.3 三表诊断

选择器仍用 v0.2 的 `rank` 入口，仅接收允许交付的资产与用户日志。以下诊断在独立裁判侧执行。表①读取已封存的结果。表②需要候选在保留初态的真实转移。表③复用前两表，并可加入更换参考策略后的一组配对成绩。所有新输出均写入单独的分析目录。

## 表①　召回与重排

在服务器的 v0.3 工作树中设置以下路径。DMC 输入是逐请求结果目录，DOPE 可以直接读取结果目录或本地归档的 `request-results.tar.gz`。

```bash
cd /share/songyf/policy-learnware-v0.3
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY=/share/songyf/RL_Learnware/.kmepoa_envs/e01_matrix_py312/bin/python
BASE=/share/songyf/policy-learnware-runs
A="$BASE/am-dmc4-20261125"
FULL="$BASE/am-fullpool-dmc4-20261125"
DOPE="$BASE/dope-ope-rkme-v02-20261125"
DOPE_JUDGE="$BASE/dope-six-v02-20261125"
OUT="$BASE/v03-diagnostics"

"$PY" scripts/drift_tables.py selection \
  --dmc-full "$FULL/results" --dmc-ablation "$A/results" \
  --dope "$DOPE/results" --dope-judges "$DOPE_JUDGE/judges" --out "$OUT/selection.json"
```

每行保留候选名单、选中回报及有效状态。DMC 损失使用原始回报，DOPE 损失按同任务、同动作协议的池内回报极差归一化。全池最优减名单最优表示召回损失，名单最优减所选回报表示重排损失。按任务汇总有效率、耗时分位数与移除最大 regret 请求后的均值。可通过 `--dmc-margin` 和 `--dope-margin` 设实用并列容差。如有全池逐候选估值和独立裁判，可在 selection 命令加入 `--dmc-random4 "$FULL/rankings/FingerTurnHard" "$A/finger/judge/truth.json"`，其他任务可重复传入各自的一组路径。程序按组合权重计算每请求随机 Top‑4 的精确期望，分开报告全部子集的召回损失与有效子集上的选策效果；耗时留空。DMC 随机四选期望归档只有任务汇总时，单列读取 `--dmc-full` 目录中的 `random4_expectation.json`；该文件缺失时表中仅包含可用的实测对照。DOPE 随机子集的精确期望和实测请求分别列示。

## 表②　定位误差从哪一步改变候选排序

以 Finger 的一步 ADM 为例。下例从旧排名取原 Top‑4，DMC 的其他任务用对应的 `inputs/<task>.json` 中的 catalog 与 manifest。可以加入原全池最优候选以分析漏召回，报告中应注明补入原因。

```bash
Q=FingerTurnHard_g02
CAT="$BASE/dmc-expansion-20261124/FingerTurnHard/catalog.json"
MAN="$A/finger/manifest.json"
RUN="$A/rankings/FingerTurnHard/$Q/adm-L1_model-return_e0_s32.json"
MODEL="$A/models/FingerTurnHard/adm-L1/model.pt"
mapfile -t IDS < <("$PY" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["shortlist"], sep="\n")' "$RUN")
"$PY" -m policy_learnware.target_judge run --trace-only --catalog "$CAT" \
  --manifest "$MAN" --request "$Q" --candidate-ids "${IDS[@]}" --out "$OUT/traces/dmc"
"$PY" -m policy_learnware.drift_diagnostics --catalog "$CAT" --dynamics "$MODEL" \
  --request "$Q" --split development --traces "$OUT/traces/dmc/$Q" --policies "${IDS[@]}" \
  --horizons 1 10 50 100 500 1000 --out "$OUT/prefix-$Q.jsonl"
"$PY" scripts/drift_tables.py prefix --traces "$OUT/prefix-$Q.jsonl" --out "$OUT/prefix.json"
```

A 逐步输入真实状态、真实动作和真实历史。B 在模型状态上重放该候选的真实动作序列。C 在模型状态上调用同一冻结候选；随机协议使用配对噪声，并在真实观测上核对是否能复现原动作。三路使用同一初态、折扣和比较窗口。输出包括各状态分量的误差、奖励和终止预测、估值越界、候选对的首次可辨错序。显著性线索来自配对回合的 bootstrap 区间。用 `--tie-margin` 指定有实际意义的回报差，首次错序按实际给定的时距报告。

跨度大于 1 的 ADM 使用骨干自己的历史锚点；`--adm-one-step` 将三路一起切成严格一步口径。DOPE 多步模型可用 `--prefix-steps 3` 检查真实前缀预热，1,000 步原轨迹还剩至多 997 步可配对。用候选的真实前缀预热属于裁判诊断，与复用者的四局专家前缀分开解释。若候选提前真实终止，其后就没有可供 B 重放的动作。表中给出比较到的步数、完整窗口数和终止/截断数；任一候选或配对局未走满指定窗口时，预测差标为仅观测前缀，排除在该时距的首次反转与表③归因分母之外。

DOPE 真轨迹须用旧 Gym / MuJoCo 2.1 裁判环境的 Python（共享盘为 `bestdice_py3810`，沿用 v0.2 的 `legacy-python`、`py38-extra` 和 MuJoCo 动态库路径）。示例如下。在三路推理时切回 `$PY` 和相应 ONNX 依赖，用该配置的 bundle catalog 与匹配的动作协议。Google 协议的配对噪声由原 16 局并行顺序决定，请保留该局数；PCM 与 ADM 协议沿用各 10 局。按正式评分中原样的任务名、日志 split 和请求 ID 填入诊断命令。DOPE 训练种子从冻结 checkpoint 读取，也可显式核对，例如 `--split medium-expert-v2 --model-seed 0`。相同动作协议和裁判初态的两套日志可以共用真轨迹。

```bash
"$JUDGE_PY" scripts/dope_judge.py --trace-only --task hopper --protocol adm-v2 \
  --catalog "$DOPE_JUDGE/catalog.jsonl" --candidate-ids "${DOPE_IDS[@]}" --out "$OUT/traces/hopper-adm-v2"
```

## 表③　区分参考质量、召回与模型漂移

`finger_reference_pair.py` 接收一个池外冻结 TorchScript actor。预先指定权重，在两个纯来源上各独立评 64 局并分别检查原门槛 876.96，生成 `qualification.json`。两侧都合格后，在原排名的四个 query resets 上生成替代日志，同时核对原日志的 requested reset、实际 reset 和首个观测。归档原裁判和全部 200 个候选继续用于两组评分。每次参考试验用新的输出目录。质检失败时仅保留质检成绩。该入口用于目标端对照实验，产生的新专家日志不计作主协议下的可用用户数据。

```bash
PAIR="$OUT/finger-reference"
"$PY" scripts/finger_reference_pair.py --catalog "$CAT" --manifest "$MAN" \
  --users "$A/finger/users_formal.json" --ranking "$RUN" --actor "$EXTERNAL_ACTOR" --out "$PAIR"
# 多请求时，在 --ranking 后列出每个请求对应的一份归档排名。
for ref in original qualified; do
  "$PY" -m policy_learnware.cli rank --catalog "$CAT" --request "$Q" --requests "$PAIR/$ref.json" \
    --budget 4 --retrieval rkme --k 4 --method model-return --dynamics "$MODEL" --out "$PAIR/$ref-rank.json"
  "$PY" -m policy_learnware.cli score --ranking "$PAIR/$ref-rank.json" --truth "$A/finger/judge/truth.json" \
    --out "$PAIR/$ref-score.json"
  "$PY" scripts/drift_tables.py selection --scored "$PAIR/$ref-score.json" "$PAIR/$ref-rank.json" \
    --out "$PAIR/$ref-selection.json"
done
"$PY" scripts/drift_tables.py evidence --selection "$PAIR/original-selection.json" \
  --replacement-selection "$PAIR/qualified-selection.json" --prefix "$OUT/prefix.json" --out "$PAIR/evidence.json"
"$PY" scripts/drift_tables.py evidence --selection "$OUT/selection.json" \
  --prefix "$OUT/prefix.json" --out "$OUT/evidence.json"
```

原参考与合格参考应各自重做 RKME 召回；对同名单重排的单独对照可复用 v0.2 的 `rank --replay-ranking`。新评分的配对同时核对逐候选、逐回合裁判回报。替代参考改变了名单时，为考察新名单内的漂移，需为新增候选补齐相同裁判轨迹，另输出 `--reference qualified` 的诊断行并交给同一 `prefix` 调用。DOPE 的 medium-expert 和 medium-replay 在同环境、同动作协议内比较。表③把这些证据连回原请求的损失分解，支持选择下一项算子消融；其本身不提供对闭环漂移的因果分解。
