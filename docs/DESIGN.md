# 设计文档（chrome_rect_align）

## 1. 背景与业务约束

硬铬电镀生产线中，单条整流槽通常挂接多组阳极挂具与陪镀件，高频采样采集每组挂具的电流密度（mA/dm²）与铬酐槽液温度（℃）。在微批分片并行聚合过程中，系统面临六类典型工程风险：

1. **五态批处理数值漂移**：同样一批挂具采样，按逐条流入、微批切分、整批一次计算、乱序到达或多整流分片并行归约时，若采用朴素浮点累加或顺序敏感统计，会产生不可复现的尾部误差。
2. **高基线大数相消与零方差除零**：高电流密度基线（如 `10^8` 量级叠加 `0.01~5.0` 波动）在直接计算平方和减均值平方时极易丢失有效精度；全恒流或空槽场景下标准差为零会触发异常。
3. **空挂具与陪镀件污染**：未挂件空位、陪镀阴极或传感器缺失哨兵值若未被零贡献掩码隔离，会拉低槽位均值并扭曲整流反馈梯度。
4. **未来窗口水位穿越**：不同整流采集卡存在时钟偏移，晚于当前因果时间水位的未来采样若提前进入当前窗，会导致训练特征泄露。
5. **烧焦极值打分上下溢**：边角拉弧或短时尖峰导致原始风险得分跨度极大（如 `[-1200, +1200]`），直接指数归一极易溢出或全归零。
6. **并发写冲突与换版污染**：配方版本切换、并发检查点提交、重复推送及迟到分片撤回若缺乏事务锁与版本隔离，会导致累积器跨版混叠或重复记账。

## 2. 模块依赖拓扑（严格 DAG）

```text
anode_jig_loader
   ├──► bath_ampere_norm
   │        ├──► tank_cell_reducer
   │        └──► burn_edge_arbiter ◄── tank_cell_reducer
   └──► tank_cell_reducer
            ├──► plating_grad_sched
            └──► rectifier_ckpt_db ◄── plating_grad_sched, burn_edge_arbiter

shadow_canary ──► anode_jig_loader, bath_ampere_norm, tank_cell_reducer,
                  plating_grad_sched, burn_edge_arbiter, rectifier_ckpt_db
ampere_replay_bench ──► 上述 7 个业务子包 + shadow_canary 公开门面（schemas / facade）
workflow.py ──► 8 个子包公开门面
http_api.py ──► workflow.py, anode_jig_loader.schemas, shadow_canary.schemas
cli.py ──► workflow.py, http_api.py, ampere_replay_bench
```

所有跨模块依赖仅通过子包公开门面（`__init__.py`、`schemas.py`、`facade.py`）进行，零循环依赖，零共享杂物模块。`shadow_canary` 只依赖既有 6 个数值/持久化子包的公开门面，不被任何产线数值模块反向依赖，因此影子链路与产线链路在进程内天然解耦。

## 3. 核心数值与状态机设计

### 3.1 24 位定点量化偏移归约

`tank_cell_reducer` 使用高精度 `decimal.Decimal` 上下文（34 位内部运算、24 位定点量化输出）维护每个槽位的偏移中心矩累加器：

- 对任意槽位分片状态 `(active_count, anchor_dec, sum_dx_dec, sum_dx2_dec)`，记录相对锚点 `anchor_dec` 的一阶偏移和与二阶偏移和。
- 合并两个分片 `A` 与 `B` 时，选择确定性共同锚点 `new_anchor = min(A.anchor_dec, B.anchor_dec)`，利用平行轴平移公式精确转换 `sum_dx_dec` 与 `sum_dx2_dec` 后直接相加。
- 锚点选择与加法均满足交换律与结合律，确保逐条、微批、合批、乱序、分片五种执行形态产生一致结果（数值偏差 `< 1e-12`），并在 `10^8` 级高基线下避免大数相消。
- 撤回迟到分片时，将待撤回分片平移至当前检查点锚点后做精确减法；若有效计数归零，直接重置为空状态。

### 3.2 微批梯度边界限幅与换版隔离

`plating_grad_sched` 在微批累积阶段只保存高精度原始分子 `grad_sum_dec` 与 `weight_sum_dec`，仅在逻辑步提交边界统一计算平均梯度、执行全局范数限幅与余弦步长衰减，确保多微批累加结果与整批单步计算严格等价。每个累加器显式绑定 `rule_version`，版本切换或回滚时自动丢弃非当前版本的未提交缓冲。

### 3.3 极端得分防溢出归一与隔离

`burn_edge_arbiter` 对槽内有效挂具的边角烧焦综合得分先减去组内最大值，再在安全指数下界内求归一权重，确保极端正负分值均不出现 `OverflowError`、`inf` 或 `NaN`，且所有有效挂具权重之和稳定为 `1.0`。

### 3.4 SQLite WAL 事务与版本状态传播

`rectifier_ckpt_db` 开启 `PRAGMA journal_mode=WAL` 与 `BEGIN IMMEDIATE` 写事务，通过三张表支撑完整状态传播：

- `bath_rule_versions`：管理铬酐槽液目标电流密度、容许漂移阈值、烧焦隔离阈值、梯度限幅与学习率，全局同一时刻仅有一个 `ACTIVE` 版本，并向下游 `bath_ampere_norm`、`plating_grad_sched`、`burn_edge_arbiter` 传播。
- `jig_commits`：以 `commit_key` 主键实现幂等去重（相同摘要重放返回幂等命中，冲突摘要报错）并记录撤回状态。
- `tank_checkpoints`：以 `(tank_id, rule_version)` 复合主键存储检查点与递增 `state_version`，写入时强制校验 `expected_state_version`，并天然隔离不同配方版本的历史累积状态。

### 3.5 有界流式内存控制

流水线按批流式消费并只持久化固定大小的槽级摘要检查点与有限窗口审计记录，不保留全量历史样本矩阵，保证 `tracemalloc` 峰值内存随单批规模呈线性 `O(N)` 增长。

### 3.6 影子试行引擎与节奏仲裁（`shadow_canary`）

针对三价铬漂移切入新配方的上线前评估，`shadow_canary` 在同一进程内构建一条与产线完全独立的候选配方流水线：

- **隔离实例**：每个试行持有独立的 `AnodeJigLoader / BathAmpereNormalizer / TankCellReducer / PlatingGradScheduler / BurnEdgeArbiter`，候选配方以 `SHADOW` 状态存在，不触发产线 `_propagate_rule`，产线整流电流、`tank_checkpoints` 与梯度时钟均不受影响。
- **独立持久化**：`shadow_trials`（试行生命周期与节奏窗口）、`shadow_batches`（以 `(trial_id, commit_key)` 为幂等键的批次账本）、`shadow_checkpoints`（影子槽级检查点）三表与产线表物理隔离，重启后由库内账本重建引擎状态，重复回放稳定命中幂等分支，乱序回放因归约交换律收敛到同一检查点。
- **节奏仲裁器**：综合最小/最大观察步数、水位跨度窗口与烧焦率、针孔率、目标偏移三类质量门，输出 `HOLD / PROMOTE / ABORT / CLOSED`。未达最小步数禁止晋升以防欠镀烧边；窗口耗尽仍证据不足则强制 `ABORT` 以防耽误换液；晋升在单事务内完成 `SHADOW -> ACTIVE` 原子切换。
- **节律重置**：晋升或回滚引发版本号变化时，产线 `PlatingGradScheduler.switch_config` 同步清空累积器与步号字典，余弦衰减从 `step_index=0` 重新开始，杜绝沿用旧配方调参进度。
- **凭据留存**：`evidence_digest` 对试行账本与检查点规范化求 SHA-256 指纹，配合 `shadow/evidence` 端点提供重启后可对账的完整证据链。
- **有界开销**：影子链路复用同一套 24 位定点归约且只保留槽级摘要，`shadow-bench` 实测影子与产线 P95 时延同量级、峰值内存随单批线性增长。

## 4. 二期演进预留挂钩

1. **动态微批面积加权装箱（Hook A）**：`JigCurrentSample` 与 `TankCellAccumulator` 已预留 `cathode_area_dm2` 与 `weighted_amp_dec` 字段，二期可在 `anode_jig_loader` 与 `tank_cell_reducer` 中接入按工件受镀面积动态装箱与面积加权分片归约。
2. **双版本影子验证与灰度回滚（Hook B，已落地）**：`bath_rule_versions.status` 扩展 `SHADOW` 状态并新增 `content_digest` 幂等列，`shadow_canary` 子包配合 `shadow_trials / shadow_batches / shadow_checkpoints` 三表，实现候选配方并行回放、节奏仲裁、原子晋升与无感回滚隔离；`ACTIVE` 单版本约束保持不变。
3. **离群分片自适应降权快照（Hook C）**：`BurnArbiterDecision` 输出每个挂具的稳定风险权重与隔离标签，二期可对接增量对账快照表，对持续漂移的阳极分片自动下调控制权重。
