# 灰度缺陷检测 · 共享内存两槽交接演示

固定尺寸的 8 位灰度 PNG 从网页提交，FastAPI 接单，NumPy 跑一个**固定权重**的
检测模型产出缺陷掩膜；掩膜写入两个共享内存槽，由本机复核进程领取后读取。
没拍清的区域可以**补拍**：上传已对齐的灰度裁图和左上角坐标，服务端用裁图覆盖
原图对应位置，只增量重算替换区外扩一像素的卷积响应，得到与整图重跑逐像素一致
的新掩膜。

## 需求对照

| 需求 | 实现 |
| --- | --- |
| 网页提交固定尺寸灰度图 | `GET /` 演示页；`POST /api/inspect` 只接受 64×64、mode `L` 的 PNG |
| FastAPI 接单 | `app/main.py` |
| NumPy 固定权重模型 | `app/model.py`，3×3 高通卷积 + 固定阈值，无训练/无持久化 |
| 两个共享内存槽 | `app/slots.py`，启动时创建容量 2 的命名段 |
| 本机复核进程 | `app/reviewer.py`，轮询结果 → 领取 → 慢读 → 校验摘要 → 释放 |
| 网页按结果号试读、可放慢 | `GET /api/results/{id}/stream?token=..&chunk_size=..&delay_ms=..` |
| 发布后限期内只能领一次 | `published` 状态 + `expires_at`；二次领取 409 |
| 过期未领则腾出槽位 | 每次状态变更与后台 sweeper 惰性回收 |
| 已领掩膜跨期限仍原样读完 | `held` 状态不受 `expires_at` 约束，摘要可校验字节完全一致 |
| 读完或断开即释放 | 流式响应的 `finally` 中 `release`，断开也会走到 |
| 迟到释放不影响新结果 | 释放需同时匹配 `result_id` 与 `claim_token`，否则 no-op |
| 慢读有空槽继续接单、满槽重试且不跑模型 | 先 `reserve()` 再推理；无空槽返回 429 `slots_full`，模型不执行 |
| 模型出错归还槽位 | 异常时 `abort()`，槽位回到 free |
| 网页显示初检掩膜 | 每次检测创建版本化文档，`GET /api/documents/{id}/mask.png` 直接看，不消耗槽位领取 |
| 补拍：裁图 + 左上角坐标覆盖原图 | `POST /api/documents/{id}/patches`（multipart：PNG 裁图 + `x`/`y`/`base_version`） |
| 只重算替换区外扩一像素的卷积响应 | `app/documents.py` 维护整图 int32 响应图，仅重算 R⊕1px 区域写回 |
| 整图掩膜与重跑修正图逐像素一致 | 阈值来自完整响应图的全局统计；int32 卷积与整图重跑共享同一代码路径，测试逐像素断言 |
| 同版补图、替换区不重叠都生效 | 乐观并发：只与 `version > base_version` 的补丁做区域相交检查，不重叠即合并到当前图 |
| 该区域在此版本之后已被补过 → 冲突 | 相交即 409 `region_conflict`，响应带冲突补丁列表与当前版本 |
| 计算期间仍能查看最近成功的完整掩膜 | 文档状态是不可变快照，算完才原子换引用；读路径不加锁 |
| 计算失败保留已生效结果 | 任何异常发生在换引用之前，旧状态原样保留；`patch_failed` 事件留痕 |
| Docker Compose 启动网页 + 复核进程 | `docker-compose.yml`（api + reviewer 共享 IPC 命名空间） |

## 槽位状态机

```
free --reserve--> reserved --commit--> published --claim--> held
  ^                  |                    |                   |
  |                abort          过期未领回收            release
  +------------------+--------------------+-------------------+
```

- **reserve 先行**：满槽时在推理之前就返回 429，保证“满槽不跑模型”。
- **published**：只能领一次，且必须在 `expires_at` 前；过期由惰性回收或 sweeper 清空并写零。
- **held**：跨过发布期限仍然可读；只在读完/断开/显式释放时归还。
- **迟到释放**：用 `claim_token` 做代际校验，旧 token 的释放是空操作。
- **兜底**：`held` 若长时间无任何读取（默认 120 s，可关），视为读者已死并回收，
  避免进程崩溃永久占槽；每次读取都会刷新该计时，正常慢读不会被误杀。

## 补拍复判（版本化文档）

每次 `POST /api/inspect` 除了把掩膜发布到共享内存槽，还会创建一个**版本化文档**
（`app/documents.py`），保存：当前修正图、完整的 int32 卷积响应图、当前掩膜、
版本号与补拍历史。网页第 3 栏直接显示初检掩膜与当前修正图，不消耗槽位领取。

### 增量重算为什么与整图重跑逐像素一致

1. 3×3 卷积在某像素处的响应只依赖它的 3×3 邻域，因此替换区 `R` 的变更最多影响
   `R` 外扩 1 像素范围内的响应值。
2. 补拍时把裁图合并进当前修正图，**只重算 `R⊕1px` 区域的响应**并写回整图响应图；
   区域卷积与整图卷积走同一代码路径（`convolve_response_region`），int32 整数
   运算无浮点误差，区域切片与整图切片逐位相等（有测试随机断言）。
3. 阈值是响应图的**全局**统计量（mean + 2σ，下限 24），用更新后的完整响应图重新
   计算，再对整图判定掩膜——所以结果与用原模型重跑修正图**逐像素一致**
   （`tests/test_documents.py` 与 `scripts/e2e_demo.py` 都对整图掩膜做相等断言）。

### 并发与冲突规则

- 补拍请求带 `base_version`（客户端裁剪时所见的文档版本）。
- 若新替换区与**任何 `version > base_version` 的已应用补丁**区域相交 →
  409 `region_conflict`，响应里带冲突补丁列表和当前版本；状态不变。
- 两个窗口从同一版补图：替换区不重叠就都能生效——即使两者的卷积邻域
  （替换区外扩 1 像素）相交，因为后到的补丁是在**已合并**的图上重算响应的。
- 客户端刷新到新版本后，同一区域可以再次补拍（旧补丁版本 ≤ 基线版本，不冲突）。

### 计算期间的可见性与失败语义

- 文档状态是**不可变快照**：新掩膜完整算完才原子替换引用，读路径不加锁，
  计算期间 `GET .../mask.png` 始终返回最近一次成功提交的完整掩膜。
  把 `PATCH_COMPUTE_DELAY_MS` 调大可以直观看到这一点。
- 重算抛错时旧状态原样保留（`patch_failed`，HTTP 500），已生效结果不受影响。

## 运行

### Docker Compose

```bash
docker compose up --build
# 网页： http://localhost:8000/
```

`api` 与 `reviewer` 通过 `ipc: shareable` / `ipc: service:api` 共享 IPC 命名空间，
因此复核进程能看到 `/dev/shm/gsbmask-0` 与 `gsbmask-1`。

### 本机直接跑

```bash
pip install -r requirements.txt
MASK_TTL_SECONDS=8 MASK_SHM_PREFIX=gsbdemo uvicorn app.main:app --port 8000
# 另开终端：
MASK_SHM_PREFIX=gsbdemo python -m app.reviewer --base-url http://127.0.0.1:8000 \
    --chunk 512 --delay-ms 200
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/inspect` | 上传 PNG，返回 `result_id` / `slot` / `digest` / `stats` / `document_id` |
| GET | `/api/results` | 当前可领取的结果 |
| GET | `/api/results/{id}` | 单个结果状态 |
| POST | `/api/results/{id}/claim` | 领取一次，返回 `claim_token` 与段名 |
| GET | `/api/results/{id}/stream` | 按块慢读（`chunk_size`、`delay_ms`） |
| GET | `/api/results/{id}/mask` | 整张读取（仍算一次领取） |
| POST | `/api/results/{id}/release` | 释放，body：`{"claim_token": "..."}` |
| GET | `/api/documents` | 文档列表（版本、补丁数、掩膜摘要） |
| GET | `/api/documents/{id}` | 文档详情（版本、统计、补拍历史） |
| GET | `/api/documents/{id}/image.png` | 当前修正图（灰度 PNG） |
| GET | `/api/documents/{id}/mask.png` | 最近一次成功生成的完整掩膜（灰度 PNG） |
| POST | `/api/documents/{id}/patches` | 补拍：multipart `file` + `x` + `y` + `base_version` |
| GET | `/api/state` | 槽位状态、文档概况、事件、模型运行次数 |

错误码：`invalid_image`(400)、`invalid_patch`(400)、`payload_too_large`(413)、
`slots_full`(429)、`model_failed`(500)、`patch_failed`(500)、
`already_claimed`/`claim_not_held`(409)、`region_conflict`(409)、
`not_claimable`(410)、`unknown_document`(404)。

## 配置

| 环境变量 | 默认 | 含义 |
| --- | --- | --- |
| `MASK_WIDTH` / `MASK_HEIGHT` | 64 / 64 | 固定尺寸 |
| `MASK_TTL_SECONDS` | 10 | 发布后领取期限 |
| `MASK_SLOT_CAPACITY` | 2 | 槽位数量 |
| `MASK_SHM_PREFIX` | 随机 | 共享内存段前缀（API 与复核进程须一致） |
| `CLAIM_IDLE_TIMEOUT_SECONDS` | 120 | 已领但无读取的回收时限，`none` 关闭 |
| `MAX_UPLOAD_BYTES` | 1 MiB | 上传上限（初检与补拍裁图共用） |
| `DOCUMENT_TTL_SECONDS` | 900 | 文档空闲回收时限 |
| `DOCUMENT_CAPACITY` | 32 | 文档数量上限，超出按最久未访问淘汰 |
| `PATCH_COMPUTE_DELAY_MS` | 0 | 补拍重算的人为延时（演示“计算期间可读旧掩膜”） |

## 测试

```bash
python -m pytest tests -q          # 51 个单元/接口测试
python -m scripts.e2e_demo         # 真 uvicorn + HTTP 的端到端自测（含补拍场景）
```

`tests/test_api.py` 覆盖：发布→领取→流式读取、尺寸/模式校验、跨期限慢读、
满槽 429 且模型未运行、模型失败归还槽位、过期回收、迟到释放不影响新结果、
断开连接释放、错误 token、空闲已领回收。

`tests/test_documents.py` 覆盖：区域卷积 == 整图卷积切片（随机断言）、
补拍后整图掩膜 == 原模型重跑修正图（含角落/边/全图/单像素替换区）、
同版相邻裁图都生效、同版重叠裁图 409 冲突且状态不变、追赶版本后可再补、
坐标/基线版本/图片格式校验、重算失败保留已生效掩膜、
计算期间读到的仍是上次成功的完整掩膜、文档 TTL 与容量淘汰。

## 已知限制 / 未完成项

- 领取状态保存在 **API 进程内存**（`SlotManager`）；API 重启后已发布结果丢失，
  但共享内存段会重新初始化为空槽，不会留下脏数据。
- 文档（修正图/响应图/掩膜/补拍历史）同样只在 **API 进程内存**，重启即失；
  有容量（LRU）与空闲 TTL 两级淘汰，长期运行不会无限增长。
- 补拍后的新掩膜**不会**重新发布到共享内存槽，复核进程只看到初检结果；
  如需复核补拍结果，要再加一条“文档版本 → 槽位”的发布通路。
- 单进程假设：槽位锁是进程内 `threading.Lock`，多 worker（`uvicorn --workers >1`）
  会各自创建同名段而互相冲突，当前只支持单 worker；横向扩展需要独立的协调层。
- 复核进程的失败重试：`--max-results` 只用于演示/测试；生产需外部监督
  （`restart: unless-stopped` 只在进程退出时生效）。
- 未做鉴权与 TLS；仅面向本机/受信网络的演示。
- 没有前端端到端自动化测试（页面 JS 只做了语法检查），仅通过接口测试覆盖逻辑。
