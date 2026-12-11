# 规格说明（chrome_rect_align）

## 1. 输入数据契约

### 1.1 挂具采样记录（`JigCurrentSample`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `tank_id` | `str` | 整流槽编号（如 `TANK-CR01`） |
| `shard_id` | `str` | 整流采集分片编号（如 `SHARD-A`） |
| `jig_id` | `str` | 阳极挂具编号（如 `JIG-001`） |
| `sample_seq` | `int` | 分片内递增序号 |
| `sample_ts_ms` | `int` | 采样时间戳（毫秒） |
| `current_density_ma` | `float \| None` | 电流密度（mA/dm²），支持高基线偏置；`None`/`NaN`/`Inf`/`-999.0` 视为无效哨兵 |
| `bath_temp_c` | `float \| None` | 铬酐槽液温度（℃） |
| `cathode_area_dm2` | `float` | 阴极受镀面积（dm²），须 `> 0`，空位可为 `0.0` |
| `is_dummy_cathode` | `bool` | 是否为陪镀件/空挂具；为 `True` 时零贡献隔离 |
| `active_mask` | `bool` | 有效位掩码；为 `False` 时零贡献隔离 |

### 1.2 因果时间水位规则

- 每次批接入携带 `watermark_ms`（若未指定则取当前批次中显式配置上限）。
- 严格满足 `sample_ts_ms <= watermark_ms` 的样本才允许进入当前计算窗；超出水位的样本归入 `future_quarantined` 列表，不得影响槽位均值、方差、梯度或烧焦权重。

## 2. 数值对齐与边界不变式

1. **五态数值等价不变式**：同一组有效采样在逐条流式、微批切分、整批聚合、随机乱序、多槽位分片五种模式下，归约得到的 `mean_cd`、`std_cd`、逻辑步更新后 `clipped_grad` 与烧焦归一权重最大绝对误差须 `< 1e-12`。
2. **掩码零贡献不变式**：向任意有效批次中插入任意数量的空挂具（`is_dummy_cathode=True`）、掩码关闭（`active_mask=False`）或缺失哨兵记录，槽位 `active_count`、`mean_cd`、`std_cd`、梯度和有效挂具烧焦权重必须与未插入前完全一致。
3. **高基线与零方差不变式**：当输入具有 `10^8` 级基准偏置与 `10^-2` 级微幅波动时，计算方差不得因大数相消坍塌为零或负数；当所有有效样本完全相同时，`std_cd == 0.0` 且归一化分数恒为 `0.0`。
4. **极值防溢不变式**：当边角烧焦原始分值同时包含 `+1200.0` 与 `-1200.0` 时，归一权重必须全部有限、非负且求和等于 `1.0`（误差 `< 1e-12`）。

## 3. 持久化与并发协议

- 数据库路径可配置为本地文件路径或 `:memory:`，文件模式下默认启用 WAL 模式。
- 写事务统一使用 `BEGIN IMMEDIATE`，防止多写者读改写竞态。
- `commit_key` 幂等：
  - 首次提交写入 `jig_commits` 并推进 `tank_checkpoints.state_version`。
  - 相同 `commit_key` 且 `payload_digest` 一致时返回幂等结果，`state_version` 与统计量不变。
  - 相同 `commit_key` 但 `payload_digest` 不一致时拒绝写入并抛出冲突错误。
- 乐观锁：调用方传入 `expected_state_version` 且与库内当前版本不符时，事务回滚并抛出乐观锁错误。
- 版本回滚：切换到历史 `rule_version` 后，下游归一化、梯度累积与烧焦仲裁立即采用目标版本参数，槽位读取目标版本对应的隔离检查点，不受废弃版本数据干扰。

### 3.1 配方发布幂等与冲突拒收

- 每条配方在写入时计算与版本号无关的规范化参数摘要 `content_digest`（`target_cd_ma / max_cd_delta / burn_threshold / max_grad_norm / learning_rate` 五参数的 SHA-256 截断）。
- 重复发布同一 `rule_version` 且 `content_digest` 一致：稳定返回幂等结果（`idempotent_replay=True`），不新增行、不改变 `ACTIVE` 约束，调用任意次数结果一致。
- 重复发布同一 `rule_version` 但参数漂移（`content_digest` 不一致）：事务回滚并抛出 `RuleVersionConflictError`（HTTP `409 rule_version_conflict`），既有配方行保持不变。
- 任意时刻全局仍只有一个 `ACTIVE` 版本；`SHADOW` 版本可与 `ACTIVE` 并存但不参与产线控制。

### 3.2 影子试行（SHADOW）隔离与对账协议

- 影子试行使用三张独立表 `shadow_trials` / `shadow_batches` / `shadow_checkpoints`，与产线 `tank_checkpoints` 物理隔离；影子回放不得推进产线 `state_version`、不得改写 `ACTIVE` 配方或产线梯度时钟。
- 影子批次以 `(trial_id, commit_key)` 为幂等键：相同摘要重放返回 `idempotent_replay=True` 且 `seq` 不变；摘要冲突抛出 `CommitConflictError`。
- 归约器满足交换律与结合律，乱序到达的批次按提交水位回放后，影子检查点（`mean_cd / std_cd / state_version / sum_dx_cd`）与规范顺序回放必须完全一致。
- 试行状态、批次账本与槽位检查点全部持久化；进程重启后重新打开库即可重建试行测速状态，重放重复批次仍为幂等 no-op，证据摘要 `evidence_digest` 保持不变。
- 试行进入 `PROMOTED` 或 `ABORTED` 终态后拒绝继续写入批次；晋升在单事务内完成 `SHADOW -> ACTIVE` 切换与旧版本退役。

### 3.3 调参节律重置协议

- 余弦衰减学习率的步号时钟绑定 `rule_version`：换方（晋升/注册激活）与回滚一旦导致版本号变化，梯度调度器必须清空未提交缓冲并将各槽位 `step_index` 重置为 `0`，禁止沿用旧配方的衰减进度。
- 影子引擎持有独立的梯度调度器实例，其步号推进与产线调度器互不影响。

### 3.4 节奏仲裁与凭据留存

- 仲裁窗口由 `min_steps / max_steps / max_watermark_span_ms` 界定，质量门包含烧焦隔离率、针孔漂移率与目标电流密度偏移上限。
- 裁决取值：`HOLD`（证据不足继续试行）、`PROMOTE`（达到最小观察窗且质量门通过）、`ABORT`（质量门越界，或观察窗耗尽仍未达到最小步数）、`CLOSED`（试行已终态）。
- 仲裁既防止切得太快导致欠镀烧边（未达 `min_steps` 不得晋升），也防止试行拖太久耽误换液（窗口耗尽强制给出 `ABORT` 结论）。
- 每次裁决与晋升均留存账本、检查点与 `evidence_digest` 作为可追溯凭据。

## 4. CLI 与 HTTP 契约

### 4.1 CLI 子命令

- `python3 -m chrome_rect_align.cli demo`（别名 `run`）：输出包含 `active_rule_version`、`parity_max_delta`、`tanks`、`quarantined_future`、`burn_quarantined`、`checkpoint_digest` 的 JSON。
- `python3 -m chrome_rect_align.cli bench --items N --batches B`：输出 `items`、`batches`、`throughput_items_per_sec`、`p95_latency_ms`、`peak_memory_kb`、`bytes_per_item` 的 JSON。
- `python3 -m chrome_rect_align.cli shadow-bench --items N --batches B`：输出影子回放与产线路径的 P95 时延对比、时延比、峰值内存与产线状态冻结标志。
- `python3 -m chrome_rect_align.cli fault-replay`（别名 `fuzz`）：执行 13 项核心故障、影子试行与等价校验并输出逐项结果 JSON，全部通过返回退出码 `0`。
- `python3 -m chrome_rect_align.cli serve --host 0.0.0.0 --port 8000`：启动多线程标准库 HTTP 服务。

### 4.2 HTTP 端点

- `GET /healthz` -> `200 {"status": "ok", "active_rule_version": ...}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /api/v1/plating/jigs` -> `200`（成功/幂等重放） / `400`（参数错误） / `409`（乐观锁或摘要冲突）
- `GET /api/v1/plating/state` -> `200 {"active_rule": ..., "checkpoints": [...]}`
- `GET /api/v1/plating/audit` -> `200 {"commits": [...], "summary": {...}}`
- `POST /api/v1/plating/rollback` -> `200 {"previous_version": ..., "active_version": ...}` / `404`（目标版本不存在） / `409`（同版本号配方内容漂移）
- `POST /api/v1/plating/retract` -> `200 {"retracted": true, "checkpoint": ...}` / `404`（记录不存在）
- `POST /api/v1/plating/shadow/trials` -> `200`（开立影子试行） / `409`（重复试行或候选版本非 `SHADOW`） / `404`（候选配方不存在）
- `POST /api/v1/plating/shadow/replay` -> `200 {"replay": ..., "verdict": ...}` / `409`（试行已终态或摘要冲突）
- `GET /api/v1/plating/shadow/verdict?trial_id=...` -> `200`（节奏裁决与质量门指标） / `404`（试行不存在）
- `GET /api/v1/plating/shadow/evidence?trial_id=...` -> `200`（账本、检查点与 `evidence_digest`） / `404`
- `POST /api/v1/plating/shadow/promote` -> `200`（晋升或中止） / `409`（裁决未放行或试行已终态）
- 未知路径 -> `404 {"error": "not_found", "path": ...}`

## 5. 二期演进接口兼容约定

- `JigCurrentSample` 新增字段需提供向后兼容默认值，避免破坏已有 JSON 载荷。
- `bath_rule_versions` 新增扩展状态（如影子验证）不得改变现有 `ACTIVE` 单版本约束；新增列通过启动时 `ALTER TABLE` 迁移补齐并带默认值，旧库可直接打开。
- 增量对账快照须独立建表并通过 `rule_version` 关联，不改动 `tank_checkpoints` 主键结构；影子表以 `trial_id` 关联，同样不触碰既有主键。
