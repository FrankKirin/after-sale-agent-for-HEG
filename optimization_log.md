# RAG 优化日志 · Optimization Log

> 韩电售后 AI 客服系统 · 检索与回答评测优化全记录
> 2026-12 → 2026-12

---

## 评测体系设计 · Evaluation System Design

### 1.1 Golden Set（黄金测试集）

47 题，覆盖 policy（23）+ manual/PDF（22）+ unanswerable（2），含多轮、歧义、弃答。

```json
{
  "id": "keg-AS-003",
  "question": "我在门店买的冰箱，收到货第5天发现制冷出了问题，可以要求退货吗？",
  "expected_behavior": "answer",
  "must_include": ["可以", "7日", "退货"],
  "must_not_include": [],
  "source_section": "退换货规定",
  "source_span": "消费者自收到产品之日起7日内，发生性能故障，消费者可以选择退货、换货或修理",
  "retrieval_keywords": ["7日", "性能故障", "退货"]
}
```

### 1.2 三层评测 · Three-Layer Evaluation

| 层 | 指标 | 工具 | 用途 |
| --- | --- | --- | --- |
| L0 索引健康 | gold_exists, gold_best_rank | `rank_collection` | 区分"语料缺失" vs "排序过低" |
| L1 检索 | Recall@1/3/5/10, MRR, nDCG | `evaluate_retrieval` | Top-k 命中 |
| L2 回答 | behavior, must_include, must_not_include | `evaluate_answers` | 端到端正确性 |
| L3 回归门禁 | 阈值断言 | `tests/e2e/test_rag_accuracy.py` | 多轮采样 mean ≥ 阈值 |

### 1.3 全库排名诊断 · Oracle Rank Diagnosis

**问题**：Recall@10 = 52%，无法区分"答案不在库里"还是"排得太低"。

**方案**：对整库排序（不是 Top-10），记录目标位置+关键词候选的真实最佳名次。

```python
# rag/vector_store.py — 与检索走同一 embedding 路径
def rank_collection(self, collection_name, query):
    result = collection.query(
        query_embeddings=[self.embeddings.embed_query(query)],
        n_results=total,  # 全库，不是 top_k
        include=["documents", "metadatas"],
    )
```

```python
# scripts/evaluate_rag.py — miss_kind 归因
if gold_candidate_count:       return "ranked_too_low"       # 库内有，排太低
if gold_chunk_count == 0:      return "missing_from_corpus"  # 库内没有
if gold_candidate_count == 0:  return "keyword_mismatch"     # 位置在，关键词对不上
```

**结果**：38/38 期望页都在库里，18 条未命中全是 `ranked_too_low` → 根因是向量语义，不是语料缺失。

### 1.4 多轮采样 · Repeated Sampling

LLM temperature 未固定，单次结果漂移（同一代码 12/24 vs 13/24）。用 `--repeat 3` 取 mean/min/max + 不稳定题目清单。

```python
# scripts/evaluate_rag.py
class RepeatedAnswerReport:
    mean_accuracy: float   # 3 轮平均
    min_accuracy: float    # 最差轮次
    unstable_cases: dict   # 通过率 0 < x < 1 的题目
```

---

## 优化记录 · Optimization Entries

### 2.1 Embedding 修复：token-id 破坏语义

**问题**：`SiliconFlowEmbeddings` 继承 `OpenAIEmbeddings`，默认 `check_embedding_ctx_length=True`，langchain 先用 tiktoken（cl100k_base）把文本编码成 token ID 再发给 API。bge-m3 的分词器是 XLM-RoBERTa 系，cl100k 的 ID 在它的词表里对应完全不同的 token。

**证据**：

```
同一文本，True 路径向量 vs 库里向量：cos = 0.9995（库里存的就是 token-id 版本）
同一文本，False 路径向量 vs 库里向量：cos = 0.2751（两条路径不在同一语义空间）
manual 页码命中@3（修复前）：5%
```

**修复**：

```python
# rag/vector_store.py
class SiliconFlowEmbeddings(OpenAIEmbeddings):
    def __init__(self, **kwargs):
        super().__init__(
            check_embedding_ctx_length=False,  # 发送原文，不发 token ID
            **kwargs,
        )
```

全量重建 policy_docs(3) + manual_docs(625)。

**效果**：

| 指标 | 修复前 | 修复后 |
| --- | ---: | ---: |
| Recall@1 | 10.53% | 68.42% |
| Recall@10 | 52.63% | 89.47% |
| manual 名次中位数 | 38 | 1 |
| manual 最差名次 | 392 | 19 |

### 2.2 切块优化：三温区混块 + 句子切断

**问题**：19 页 497 字块同时含"冷藏温度可在8℃~2℃""变温温度可在-20℃~8℃""冷冻温度可在-15℃~-25℃"三段，向量是三个主题的平均。查询"变温室范围"时，这个块既像冷藏又像冷冻又像变温，排到 11 名。

**证据**：

```
chunk 19::11 (497字)：
  "冷藏温度可在8℃~2℃之间连续循环调节"
  "变温温度可在-20℃~8℃之间连续循环调节"
  "冷冻温度可在-15℃~-25℃之间连续循环调节"
  → 一个块装三个温区，向量被平均
```

**修复**：`_step_marker_cut` 在打包溢出时回退到编号小标题处切分。

```python
# rag/chunker.py
_STEP_MARKER_PATTERN = re.compile(r"\d{1,2}\.[^。]{2,20}")

def _step_marker_cut(text: str) -> int:
    window = text[-120:]  # 只认尾部窗口内的标记
    matches = list(_STEP_MARKER_PATTERN.finditer(text, len(text) - 120))
    if not matches:
        return -1
    return matches[-1].start()  # 回退到"3.冷冻室温度设置"处切
```

故障表线性化：双栏对照表转成行式列表，每行"现象→查看"成对进 prompt。

**效果**：temp-003 从 rank 17 → 1（新块 `19::18` 开头就是"3.冷冻室温度设置"，同时含 `冷冻室` 和 `-15℃~-25℃`）。

### 2.3 Reranker：向量排序不够时的精排

**问题**：剩余 5 个 case gold 名次 11–19，向量排序已到位但顺序不对。reranker（cross-encoder）能看 query+chunk 联合编码，比向量相似度更精确。

**修复**：接入 `BAAI/bge-reranker-v2-m3`，对 top-30 候选重排。

```python
# rag/reranker.py — 查询侧，不改索引
scores = reranker.compute_score([[query, chunk] for chunk in candidates])
ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
```

**效果**：5 个 case 解决，Recall@10 = 100%。

### 2.4 评测口径：子序列匹配解锁改写假失败

**问题**：`must_include` 用精确子串匹配，答案改写措辞就挂。

```
golden: must_include = ["热食品"]
答案:   "检查是否放入热的食品过多"
精确子串: "热食品" in "检查是否放入热的食品过多" → False（"热"和"食品"之间插了"的"字）
语义:   完全正确，但字面不匹配 → 假失败
```

**修复**：≥3 字关键词改子序列匹配（字符按原序出现即可，容忍插入词）；禁用词维持字面子串（否定表述"不可以退货"天然包含"可以退货"，子序列会误杀）。

```python
# scripts/evaluate_rag.py
_SUBSEQUENCE_MIN_CHARS = 3

def _keyword_in_answer(keyword, answer):
    normalized_kw = _normalize_keyword(keyword)  # 去引号、去空白
    normalized_ans = _normalize_text(answer)
    if len(normalized_kw) < _SUBSEQUENCE_MIN_CHARS:
        return normalized_kw in normalized_ans  # 短词：字面子串
    iterator = iter(normalized_ans)
    return all(char in iterator for char in normalized_kw)  # 长词：子序列
```

**效果**：4 条假失败解锁（pdf-fault-002/003/004、pdf-safe-002）。

### 2.5 路由修复：报废回收误判 general

**问题**："冰箱报废后应如何处理"被 router 判成 `general`，`general_node` 不检索、直接用通用知识回答，0 引用，丢了原文"不应随意丢弃，请交由有废弃电器电子产品处理资格的企业处理"。

**修复**：router prompt 补判断规则——报废/回收/处理 → manual。

**效果**：recycle-001 路由修正为 manual，引用 page 36 原文。

---

## 当前基线 · Current Baseline

| 指标 | 数值 |
| --- | --- |
| 语料规模 | policy 3 + manual 642 |
| Recall@10 | 100% |
| manual 名次中位数 | 1 |
| 回答准确率（3 轮采样） | 84% |
| 弃答误答率 | 0 |

---

## 未完成 · Pending

| 项 | 状态 | 阻塞原因 |
| --- | --- | --- |
| 多轮评测 | 未实现 | golden set 仅 2 条多轮样本，需补 `turns` 结构数据 |
| 忠实度评测 | 未实现 | 需先定打分方式（规则 vs LLM judge vs 混合） |
| 引用质量 | 部分实现 | `citation_hit` 已可算，`fallback_ratio`（兜底引用占比）未统计 |
| `build_citations` fallback | 已知缺陷 | 模型没给 `[S#]` 时把前 3 个文档当引用，需量化后决定是否改 0 |
| PDF 元数据补全 | 未做 | `issue_type`/`zone`/`variant` 字段 schema 有、索引无，`manual_retriever` 过滤空转 + 回退 |
| 近重复去重 | 未做 | 18–26 页同一说明重复 9 次（不同型号面板），top-k 里挤占名额 |
| 流式输出 | 未做 | 前端无 SSE/WebSocket，LLM 生成 10s+ 只能等 spinner |
| 用户认证 | 未做 | 无登录/注册/权限 |
