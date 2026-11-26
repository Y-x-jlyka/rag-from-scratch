# rag-from-scratch

**零依赖**从零手写一个 RAG（检索增强生成）系统，只用 Python 标准库，不借助任何 LLM/向量库框架——目的是把 RAG 的每个环节拆开看懂。

```bash
python3 demo_mini_rag.py    # 无需安装任何第三方包，Python 3.10+ 即可运行
```

## 流水线

```
文档 → 切分(Splitter) → 向量化(Embedding) → 入库(VectorStore)
                                                    ↓
提问 → 向量化 → 相似度检索(Retriever) → 组装上下文(PromptBuilder) → 生成回答(Generator)
```

| 组件 | 文件 | 实现要点 |
| --- | --- | --- |
| 切分 | `mini_rag/splitter.py` | 滑动窗口 + chunk_overlap，防止语义被切断 |
| 向量化 | `mini_rag/embedding.py` | 词元（英文整词 + 汉字 + 中文 bigram）经 md5 确定性哈希到固定 64 维词袋向量 |
| 存储 | `mini_rag/vector_store.py` | 余弦相似度暴力检索 + metadata 过滤 |
| 检索 | `mini_rag/retriever.py` | query 向量化 → top-k 召回 |
| 生成 | `mini_rag/answer_generator.py` | 规则拼装（教学占位，真实系统接 LLM） |

## 关键设计取舍

1. **为什么向量维度必须固定**：文档与查询要落在同一空间做余弦比较，动态建词表会导致维度对不上——所以用「确定性哈希」代替「预统计词表」，任意时刻对同一词元得到同一维度。
2. **为什么中文要补 bigram**：中文无空格分词，单字切分太粗（「退」「款」分开匹配噪声大）；相邻二字组合让「退款」「发票」「物流」等关键词精确命中。
3. **它的局限（也是真实 RAG 存在的理由）**：哈希词袋只做字面匹配，语义相近但字面不同的词无法关联；top-k 检索没有阈值，语料中不存在的内容也会被「硬凑」召回——这正是生产系统需要语义 Embedding 模型与相似度阈值的原因。

## 来源

提取自个人项目 ai-agent-ecommerce 的 `app/rag_principles` 模块，独立成仓。
