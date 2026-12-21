# Week16 예습과제 — 유다연

- **전체 리뷰:** Lost in the Middle: How Language Models Use Long Contexts (Liu et al., 2023, TACL 2024) — https://arxiv.org/abs/2307.03172
- **Intro 리뷰:** Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (Zheng et al., 2023, NeurIPS D&B) — https://arxiv.org/abs/2306.05685

---

## 1. Lost in the Middle: How Language Models Use Long Contexts (전체 리뷰)

### 1.1 문제 제기
최근 LLM은 컨텍스트 길이가 점점 길어지고 있습니다(4K → 16K → 100K). 하지만 긴 입력을 **받을 수 있다는 것**과 그 안의 정보를 **잘 활용한다는 것**은 다른 문제입니다. 이 논문은 "관련 정보가 입력의 **어느 위치**에 있느냐에 따라 성능이 달라지는가?"를 통제된 실험으로 확인합니다.

### 1.2 실험 설정
**(1) Multi-document QA**
- NaturalQuestions-Open의 질문에 대해, 정답이 들어 있는 문서(gold document) 1개와 정답이 없는 방해 문서(distractor, Contriever로 검색) k−1개를 함께 입력으로 줍니다.
- 두 가지 변수를 조절합니다.
  - **입력 길이**: 문서 수 10 / 20 / 30개
  - **정답 위치**: gold document를 맨 앞, 중간, 맨 뒤 등으로 이동
- 지표는 정답 문자열이 출력에 포함되는지를 보는 accuracy입니다.

**(2) Synthetic key-value retrieval**
- JSON 형태의 (UUID key, UUID value) 쌍 수십~수백 개(75/140/300개)를 주고, 특정 key의 value를 그대로 찾아 출력하게 합니다.
- 자연어 이해가 필요 없는 가장 단순한 "찾아서 복사하기" 과제로, 순수하게 입력 위치에서 정보를 꺼내는 능력을 측정합니다.

**모델:** GPT-3.5-Turbo(4K, 16K), Claude-1.3(8K, 100K), MPT-30B-Instruct, LongChat-13B(16K) 등 (일부 실험에 GPT-4 추가).

### 1.3 핵심 결과
1. **U자형 성능 곡선**: 관련 정보가 입력의 **맨 앞(primacy)**이나 **맨 뒤(recency)**에 있을 때 성능이 가장 높고, **중간**에 있을 때 크게 떨어집니다. 사람의 serial-position effect와 비슷한 모습입니다.
2. **중간 위치는 문서를 안 주는 것보다 나쁠 수 있음**: GPT-3.5-Turbo는 20~30개 문서 설정에서 정답 문서가 중간에 있을 때, 문서 없이 답하는 closed-book 성능보다 낮았습니다.
3. **입력이 길수록 성능 하락**: 문서 수가 늘어나면 전반적인 성능이 내려갑니다.
4. **Extended-context 모델이 더 잘 쓰는 것은 아님**: 입력이 두 버전 모두에 들어가는 길이라면 GPT-3.5-Turbo 4K와 16K, Claude 8K와 100K의 성능 곡선은 거의 같습니다. 컨텍스트 창을 늘린다고 활용 능력이 좋아지지는 않았습니다.
5. **Key-value retrieval에서도 같은 현상**: 일부 모델(Claude)은 거의 완벽했지만, 여러 모델이 단순 복사 과제에서도 중간 위치 key에서 성능이 떨어졌습니다.

### 1.4 원인 분석 (왜 이런 현상이 생기는가?)
- **모델 구조**: encoder-decoder 모델(Flan-T5-XXL, Flan-UL2)은 학습 때 본 길이 안에서는 위치에 덜 민감했습니다(bidirectional encoder 덕분으로 추정). 하지만 학습 길이를 넘어가면 이들도 U자형이 나타났습니다.
- **Query-aware contextualization**: 질문을 문서 앞과 뒤에 모두 넣으면(decoder-only 모델이 문서를 읽을 때 질문을 미리 보도록) key-value retrieval은 거의 완벽해졌지만, multi-document QA에는 효과가 적었습니다.
- **Instruction tuning**: instruction tuning 데이터는 보통 지시문이 입력 앞에 있어서 원인일 수 있다는 가설을 검증했습니다. 하지만 base 모델(MPT-30B)도 U자형을 보여, instruction tuning만의 문제는 아니었습니다. 다만 instruction tuning이 최고·최저 성능 차이를 조금 줄였습니다.

### 1.5 사례 연구: Open-domain QA에서 문서를 몇 개 넣어야 하나?
- Retriever(Contriever)가 가져오는 문서 수를 늘리면 **recall은 계속 증가**하지만, reader(LLM)의 정확도는 약 20개 문서 근처에서 **포화**됩니다.
- 즉 문서를 많이 넣는 것이 꼭 도움이 되지 않으며, 늘어난 컨텍스트 비용에 비해 이득이 작습니다. 검색 결과 순서 재정렬(reranking)이나 문서 수 줄이기가 더 효과적일 수 있다는 시사점을 줍니다.

### 1.6 기여 및 의의
- 긴 컨텍스트 모델을 평가할 때 "길이만 보지 말고 **위치별 성능**을 봐야 한다"는 평가 프로토콜을 제안했습니다. 이후 needle-in-a-haystack 등 위치 기반 long-context 평가의 토대가 되었습니다.
- RAG 설계에 실용적인 지침을 줍니다: 중요한 문서는 앞이나 뒤에 배치하고, 불필요하게 많은 문서를 넣지 말 것.

### 1.7 한계 및 생각해 볼 점
- 2023년 모델 기준입니다. 이후 긴 컨텍스트 학습과 위치 인코딩 기법(RoPE 스케일링 등)이 발전해 최신 모델에서도 같은 정도로 나타나는지는 따로 확인해야 합니다.
- 과제가 "정답 문서 1개 찾기"로 단순합니다. 여러 문서를 종합해야 하는 multi-hop 추론에서는 위치 효과가 어떻게 바뀌는지 궁금합니다.
- 원인에 대해서는 가설 수준의 분석이 많고, attention 분포 등 모델 내부를 직접 들여다본 분석은 부족합니다.
- 정답 포함 여부로만 평가해 답변 품질이나 hallucination은 따로 보지 않았습니다.

---

## 2. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (Introduction 리뷰)

### 2.1 배경
- ChatGPT, Vicuna처럼 SFT와 RLHF로 학습된 채팅 어시스턴트는 사람이 더 선호하는 답변을 만듭니다. 하지만 **MMLU, HELM 같은 기존 벤치마크**는 객관식이나 짧은 답 위주의 core knowledge 평가라, 이런 **사람 선호(human preference)의 차이**를 잘 잡아내지 못합니다.
- 예를 들어 대화 데이터로 fine-tuning한 Vicuna-13B와 base LLaMA-13B는 기존 벤치마크 점수는 비슷하지만, 실제 사용자는 Vicuna의 답을 훨씬 선호합니다. 즉 **벤치마크 점수와 사용자 체감 사이에 차이**가 있습니다.
- 사람이 직접 평가하는 것이 가장 정확하지만 느리고 비쌉니다.

### 2.2 제안
1. **두 가지 human preference 벤치마크**
   - **MT-Bench**: 8개 카테고리(writing, roleplay, reasoning, math, coding, extraction, STEM, humanities)에 걸친 80개 **multi-turn** 질문. 대화 흐름 유지와 지시 따르기 능력을 봅니다.
   - **Chatbot Arena**: 사용자가 익명의 두 모델과 동시에 대화한 뒤 더 나은 쪽에 투표하는 crowdsourcing 플랫폼. 실제 사용 환경의 다양한 질문을 반영합니다.
2. **LLM-as-a-judge**: GPT-4 같은 강력한 LLM을 평가자로 써서 사람 평가를 대체·근사하는 방식을 체계적으로 검토합니다 (pairwise 비교, 단일 답변 점수화, reference-guided 채점).

### 2.3 Intro에서 밝힌 문제의식과 주요 결과
- LLM judge의 한계로 **position bias**(먼저 나온 답 선호), **verbosity bias**(긴 답 선호), **self-enhancement bias**(자기 답 선호), **수학·추론 채점 능력 부족**을 짚고, 일부 완화 방법(위치 바꿔 평가, few-shot, CoT, reference 제공)을 제안합니다.
- **GPT-4 judge는 사람 평가와 80% 이상 일치**하며, 이는 사람끼리의 일치도와 비슷한 수준입니다. 그래서 LLM-as-a-judge가 확장 가능하고 설명 가능한 사람 선호 근사 방법이 될 수 있다고 주장합니다.
- 기존 벤치마크와 LLM judge 기반 벤치마크는 서로를 보완하는 **hybrid 평가**가 바람직하다고 봅니다.
- MT-Bench 질문, 전문가 투표 3K개, Chatbot Arena 대화 30K개를 공개합니다.

### 2.4 Intro를 읽고 든 생각
- "사람과 80% 일치"는 인상적이지만, 사람끼리도 의견이 갈리는 주관적 질문이 많아 일치도의 의미를 질문 유형별로 나눠 봐야 할 것 같습니다.
- GPT-4가 평가자이면서 평가 대상이기도 해서 self-enhancement bias가 결과에 얼마나 영향을 줬는지 본문에서 확인하고 싶습니다.
- Week16 다른 논문(Lost in the Middle)과 연결하면, 긴 두 답변을 비교할 때 LLM judge에 나타나는 position bias도 "입력 위치에 따른 정보 활용 차이"와 관련 있을 수 있다는 점이 흥미롭습니다.
