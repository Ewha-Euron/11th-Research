# Week13 예습과제 — 유다연

> **(1) 논문 리뷰**
> - **[Semi-automation]** From human experts to machines: An LLM supported approach to ontology and knowledge graph construction → **전체 리뷰**
> - **[PagedAttention]** Efficient Memory Management for Large Language Model Serving with PagedAttention → **Introduction 리뷰**

---

## 📄 Paper 1. From human experts to machines: An LLM supported approach to ontology and knowledge graph construction

| 항목 | 내용 |
|---|---|
| 저자 | Vamsi Krishna Kommineni, Birgitta König-Ries, Sheeba Samuel |
| 소속 | Friedrich Schiller University Jena, German Centre for Integrative Biodiversity Research (iDiv), Max Planck Institute for Biogeochemistry 등 |
| 출처 | arXiv:2403.08345 (2024.03) |
| 키워드 | Ontology, Knowledge Graph, LLM, RAG, Competency Question, LLM-as-a-judge, Human-in-the-loop |

### 한 줄 요약
도메인 전문가에게 크게 의존하던 **온톨로지·지식 그래프(KG) 구축 과정**을 **오픈소스 LLM(Mixtral 8x7B)** 으로 **반자동화**하는 6단계 파이프라인을 제안하고, 생물다양성 분야 딥러닝 논문에서 "DL 방법론 provenance" KG를 만들어 **judge LLM**으로 평가한 연구.

### 0. 배경 지식
- **온톨로지(Ontology)**: 도메인의 개념(class)과 관계(property)를 정의한 스키마. KG의 **TBox**(Terminological Box)에 해당.
- **지식 그래프(KG)**: 온톨로지에 맞춰 실제 개체(individual)와 관계를 표현한 그래프. **ABox**(Assertional Box)에 해당.
- **Competency Question (CQ)**: "이 온톨로지/KG가 답할 수 있어야 하는 질문" 목록. 온톨로지의 범위와 요구사항을 정의하는 데 사용.
- **PROV-O**: 데이터의 출처·이력(provenance)을 표현하는 W3C 표준 온톨로지.

### 1. Introduction — 문제의식
- 온톨로지·KG 구축은 노동집약적이다. 전문가가 CQ 정의, 엔티티/관계 타입, 계층 구조, 인스턴스 작성, 데이터 품질 관리까지 직접 해야 한다.
- 핵심 질문: **전문가의 도메인 지식은 살리면서 구축 비용을 줄일 수 있을까?** → LLM을 이용한 (반)자동화 파이프라인 제안.
- 적용 사례: 생물다양성 연구에서 딥러닝을 활용한 논문들의 **재현성(reproducibility)** 문제. 논문 속 DL 파이프라인 정보(데이터, 모델 등)를 KG로 구조화하는 것이 목표.

### 2. Related Work
- LLM은 KG completion, ontology refinement, 질의응답 등 지식 공학 전반에 활용되고 있음 (Meyer et al., Pan et al. 서베이).
- Cohen et al.: LLM 내부 지식으로부터 KG 추출 / Funk et al.: LLM으로 개념 계층 구축(is-a 관계만).
- **기존 연구의 한계**
  - 대부분 GPT-3.5/GPT-4 같은 **상용 모델** 사용 → 대규모 적용 시 비용 부담
  - **기존 온톨로지 재사용**까지 포함한 전체 파이프라인은 없음
- **본 논문의 주장**: 오픈소스 LLM으로 온톨로지·KG 구축 전 과정을 다루는 **최초의 end-to-end 반자동 파이프라인**.
- 단, LLM이 전문가 간 협의·합의를 대체하는 것은 아니며 **온톨로지스트의 생산성을 높이는 보조 도구**라는 입장.

### 3. Method — 6단계 반자동 파이프라인

```mermaid
flowchart LR
    A["① 데이터 수집<br/>생물다양성 DL 논문"] --> B["② CQ 생성<br/>ChatGPT-3.5 + 전문가 👤"]
    B --> C["③ 온톨로지 생성<br/>CQ → 개념·관계 → TBox"]
    B --> D["④ CQ 답변 생성<br/>RAG"]
    A --> D
    C --> E["⑤ KG 구축<br/>답변 → 온톨로지 매핑"]
    D --> E
    E --> F["⑥ 평가<br/>Judge LLM + 전문가 👤"]
    D --> F
```

> 👤 = Human-in-the-loop (② CQ 생성, ⑥ 평가 단계)

#### ① 데이터 수집
- 저자들의 이전 연구(생물다양성 연구의 DL 활용에 대한 systematic review) 데이터셋 재사용. 생물다양성 전문가가 제시한 키워드로 수집된 논문들.
- 도메인 전문가 2명이 **61편**을 선별하고, 재현성 관련 변수를 수작업으로 추출.
- 이 중 **처음 5편만** 실험에 사용.

#### ② CQ 생성 (👤)
- ChatGPT-3.5(웹 인터페이스)로 DL 파이프라인 provenance에 관한 CQ 초안 생성.
- 전문가 2명이 CQ를 다듬고 새 CQ를 추가 → 최종 **40개 CQ**.

#### ③ 온톨로지 생성 (TBox)
두 단계 프롬프팅으로 진행:
1. **개념·관계 추출**: CQ에서 개념과 관계를 추출 (지시문 + 예시 CQ와 기대 출력을 프롬프트에 포함)
2. **온톨로지 생성**: 기본 온톨로지 구조를 in-context 예시로 주고, **PROV-O를 foundational ontology로 재사용**하도록 하여 추출된 개념·관계로 온톨로지 작성

→ 결과물: **DLProv** 온톨로지

#### ④ CQ 답변 생성 (RAG)
- 5편 논문을 대상으로 **RAG**를 이용해 40개 CQ의 답변 생성.
- LLM 답변의 중복·반복 내용은 간단한 텍스트 후처리로 제거.

#### ⑤ KG 구축
- 입력: 후처리된 CQ 답변 + 해당 질문 + LLM이 만든 온톨로지
- LLM이 답변에서 엔티티·관계·개념을 추출해 **온톨로지에 매핑** → 논문별 KG(Turtle 형식) 생성
- 예시 (Listing 1.1, Klein et al. 2015): `DeepLearningPipeline` 개체가 `DataFormat` 개체 2개("Audio Spectrogram", "Image data")와 연결됨

#### ⑥ 평가 (👤)
- **CQ 답변 평가**: judge LLM이 사람이 작성한 정답(ground truth)과의 일치도를 **0~10점**으로 채점
  - 6점 이상 → **Right** / 3점 미만 → **Wrong** / 그 사이 → **Partial**
  - 전문가 1명도 같은 기준으로 라벨링하여 judge LLM과 비교
- **KG 평가**: judge LLM이 KG의 각 individual이 연결된 CQ 답변에 실제로 등장하는지 확인 (온톨로지 개념을 매개로 individual ↔ 답변 연결)
- Ragas, Tonic Validate 같은 RAG 평가 도구는 **OpenAI API 키가 필요**해 쓰지 않고, 오픈소스 LLM 기반 judge를 직접 구성

### 4. 실험 설정

| 항목 | 설정 |
|---|---|
| 모델 선택 | Llama 2-70B, Mixtral 8x7B, Falcon-40B 출력을 수작업으로 비교 → **Mixtral 8x7B** (sparse MoE) 선택, 온톨로지 생성 단계부터 사용 |
| Temperature | 10⁻⁵ (거의 결정적인 출력) |
| 최대 토큰 | 25,000 |
| RAG chunk size / overlap | 2,500 / 100 |
| 하드웨어 | NVIDIA A100 80GB 1장 (Jena 대학 Draco 클러스터) |
| 공개 여부 | 코드·프롬프트·데이터 GitHub 공개 |

### 5. Results

**(1) 생성된 산출물**
- CQ **40개**
- DLProv 온톨로지: 클래스 **45개**, 관계 **41개**, 공리(axiom) **365개**
- 다만 재사용은 피상적: PROV-O의 **3개 클래스 하위에만** 개념을 추가했고, object property 재사용은 **없음**. MLSchema를 재사용 대상으로 준 추가 실험에서도 클래스 **1개만** 재사용.

**(2) CQ 답변 평가: judge LLM vs 사람**
- 5편 × 40 CQ = **200개 답변 중 42개 불일치** → 일치율 약 **79%**
- 불일치의 대부분은 사람이 **Partial**로 본 답변을 judge LLM이 **Wrong**으로 판단한 경우 → judge가 부분 정답에 더 엄격함

**(3) KG 평가: CQ 답변과 일치하는 KG individual 비율 (Table 1)**
- 프롬프트 버전 × CQ 답변 버전 조합(4가지)별로 측정
- 가장 좋은 KG 기준, 5개 KG 전체에서 **203개 individual 중 142개(약 70%)** 가 CQ 답변과 일치
- 논문별 편차가 큼: 최고치 기준 Mahmood et al.(2016)은 약 92%, Klein et al.(2015)은 약 24%. 일부 조합에서는 의미 있는 KG 자체가 생성되지 않음(X 표시)

### 6. Discussion & Limitations
- **단계 분할이 필요했던 이유**: 논문 전체에서 한 번에 KG를 추출하면 쓸 만한 결과가 거의 나오지 않음 → 6단계로 분해
- LLM이 불필요한 설명을 덧붙여 후처리가 필요했고, 라이브러리·SPARQL 호환을 위해 출력 형식을 고쳐야 하는 경우도 있었음
- **한계**
  1. **일관성 없는 KG 생성**: 정보가 없을 때 "Not Specified" 개체를 만들기도, 아예 생략하기도 함
  2. **중복 individual**: 정보를 잘 잡지 못하면 한 클래스에 여러 개체 생성
  3. **프롬프트 민감도**: 입력 순서 같은 사소한 변화에도 출력이 달라짐 → 시행착오로 프롬프트를 개선하고 in-context 예시로 변동성 완화
  4. **환각(hallucination)·검색(retrieval) 품질** 문제
  5. **평가 도구 제약**: 기존 RAG 평가 도구의 OpenAI 의존성

### 7. Conclusion & Future Work
- 오픈소스 LLM이 전문가의 **assistant / co-pilot**으로서 온톨로지·KG 구축에 드는 노력과 시맨틱 웹 전문성 요구를 줄일 수 있음을 보임
- 단, 자동 생성된 KG의 평가에는 **human-in-the-loop 유지를 권장**
- **향후 연구**: 다른 하드웨어·오픈소스 LLM에서의 결과 변동성 분석, 프롬프트 민감도와 하드웨어 의존적 변수 초기화의 영향 분석, DLProv와 다른 ML/DL 온톨로지 간 매핑, 실제 프로젝트 적용

### 8. 리뷰 의견

**👍 강점**
- 상용 API 없이 **오픈소스 LLM만으로** 온톨로지 → KG → 평가까지 전 과정을 구성. 비용·데이터 보안 측면에서 실용적이고, 코드·프롬프트 공개로 재현 가능성을 높임
- "한 번에 추출하면 실패한다 → 작게 쪼개면 된다"는 실패 경험을 공유한 점이 실무적으로 유용
- CQ 기반 온톨로지 설계라는 전통적 온톨로지 공학 방법론을 LLM 파이프라인에 자연스럽게 녹여냄

**🤔 한계 / 비판**
- **실험 규모가 매우 작음**: 논문 5편, CQ 40개, annotator 1명. 일반화가 어렵고, Cohen's κ 같은 일치도 통계 없이 불일치 개수만 보고함
- **KG 평가 기준의 한계**: "individual이 CQ 답변에 등장하는가"만 확인하므로, RAG 답변 자체가 틀리면 그 오류가 KG로 옮겨가도 "일치"로 처리됨. 원문·정답 대비 precision/recall 평가가 필요해 보임
- **judge LLM의 신뢰성**: 일치율 79%에 Partial 판단에서 체계적으로 엄격함. 결국 사람의 검증이 필요하다는 점에서 abstract의 "minimal to no involvement" 표현은 다소 과장
- **온톨로지 재사용이 얕음**: PROV-O 클래스 3개 하위에만 추가, object property 재사용 0 → 기존 온톨로지를 이해하고 연결하는 능력은 아직 부족
- 모델 선택이 정성적 비교에만 의존함

**💡 생각해볼 점**
- **Structured output(JSON schema, constrained decoding)** 이나 **entity resolution** 단계를 추가하면 형식 오류와 중복 individual 문제를 줄일 수 있지 않을까?
- 컨텍스트가 길고 instruction following이 더 좋은 최신 오픈소스 모델이라면 "한 번에 추출"도 가능해질까, 아니면 단계 분할이 여전히 유효할까?
- judge를 여러 LLM으로 앙상블하거나 사람 평가와의 상관을 정량화하면 평가 자동화의 신뢰도를 높일 수 있을 것

---

## 📄 Paper 2. Efficient Memory Management for Large Language Model Serving with PagedAttention (Introduction)

| 항목 | 내용 |
|---|---|
| 저자 | Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica |
| 소속 | UC Berkeley, Stanford, UC San Diego 등 |
| 출처 | SOSP '23 (arXiv:2309.06180) |
| 키워드 | LLM Serving, KV Cache, Memory Fragmentation, Virtual Memory, Paging, vLLM |

### 한 줄 요약
LLM 서빙의 처리량(throughput)을 제한하는 **KV cache 메모리 낭비** 문제를 OS의 **가상 메모리·페이징** 아이디어를 빌린 **PagedAttention**으로 해결하고, 이를 기반으로 한 서빙 엔진 **vLLM**을 제안.

### 0. 배경: KV cache란?
- Transformer 디코더는 토큰을 하나씩 생성(autoregressive)하며, 매 스텝마다 이전 모든 토큰의 Key/Value 벡터가 필요하다.
- 이를 매번 다시 계산하지 않도록 GPU 메모리에 저장해 두는 것이 **KV cache**. 생성이 진행될수록 커지고, 요청마다 길이가 다르며, 최종 길이를 미리 알 수 없다.

### 1. 문제 제기: LLM 서빙은 비싸다
- 클라우드 기업들이 LLM 서비스를 앞다퉈 내놓고 있지만, 많은 GPU가 필요해 운영 비용이 큼. LLM 요청 1건이 기존 키워드 검색 쿼리보다 **약 10배** 비쌀 수 있다는 추정을 인용
- 따라서 **처리량을 높여 요청당 비용을 낮추는 것**이 중요

### 2. 병목은 메모리, 그중에서도 KV cache (Figure 1)
- 13B 모델을 A100 40GB에서 서빙할 때의 메모리 구성:
  - 모델 파라미터: **26GB (약 65%)**, 서빙 내내 고정
  - KV cache: **30% 이상**, 요청마다 동적으로 할당·해제
  - 나머지: activation 등 소량
- LLM 생성은 토큰을 순차적으로 만드는 **memory-bound** 작업이라 GPU 연산 능력을 다 쓰지 못함 → 여러 요청을 **배치**로 묶어야 효율이 오름
- 그런데 배치 크기는 KV cache를 담을 메모리에 의해 제한됨 → **KV cache를 얼마나 효율적으로 관리하느냐가 곧 throughput을 결정**
- Figure 1 오른쪽: 기존 시스템은 배치 크기에 따라 KV cache 메모리가 급격히 늘어나지만, vLLM은 이 증가를 완만하게 만들어 throughput을 크게 높임

### 3. 기존 시스템의 문제점
기존 서빙 시스템(FasterTransformer, Orca)은 딥러닝 프레임워크가 텐서를 연속 메모리에 두기를 요구하기 때문에, **요청별 KV cache를 연속된(contiguous) 메모리 공간**에 저장한다. 하지만 KV cache는 동적으로 늘고 줄며 최종 길이도 알 수 없어 다음 문제가 생긴다.

| 문제 | 원인 | 결과 |
|---|---|---|
| 예약(reserved) 낭비 | 요청의 **최대 길이**(예: 2048 토큰)만큼 미리 할당하고 요청이 끝날 때까지 통째로 점유 | 아직 쓰이지 않은 공간도 다른 짧은 요청이 사용할 수 없음 |
| 내부 단편화 | 실제 출력 길이가 할당 크기보다 짧음 | 끝까지 쓰이지 않는 공간 발생 |
| 외부 단편화 | 요청마다 사전 할당 크기가 달라 할당 사이에 빈틈이 생김 | 남은 메모리를 활용하지 못함 |
| 메모리 공유 불가 | parallel sampling, beam search처럼 한 요청이 여러 시퀀스를 만들어도 시퀀스별로 별도의 연속 공간에 저장 | 공유할 수 있는 KV cache를 중복 저장 |

- **Figure 2**: 기존 시스템에서 실제 토큰 상태를 저장하는 데 쓰이는 KV cache 메모리는 **20.4% ~ 38.2%** 에 불과 (vLLM은 약 96.3%)

### 4. 제안: PagedAttention
- OS의 **가상 메모리와 페이징**에서 영감을 받은 attention 알고리즘
- KV cache를 **고정 크기 블록(block)** 으로 나누고, 각 블록에 일정 개수 토큰의 Key/Value를 저장. 블록들은 **물리 메모리상에서 연속일 필요가 없음**

| OS 가상 메모리 | PagedAttention / vLLM |
|---|---|
| 페이지 (page) | KV 블록 (block) |
| 바이트 (byte) | 토큰 (token) |
| 프로세스 (process) | 요청 (request) |

- 효과
  - 작은 블록을 **필요할 때마다(on demand)** 할당 → 내부 단편화 완화
  - 모든 블록의 크기가 같음 → 외부 단편화 제거
  - **블록 단위 공유** → 같은 요청의 여러 시퀀스 사이, 나아가 서로 다른 요청 사이에서도 KV cache 공유 가능

### 5. vLLM과 주요 결과
- PagedAttention 기반의 고처리량 분산 LLM 서빙 엔진. KV cache 메모리 낭비를 거의 0에 가깝게 줄이는 것이 목표
- PagedAttention과 함께 설계된 **블록 단위 메모리 관리** + **선점형(preemptive) 요청 스케줄링**
- GPT, OPT, LLaMA 등 다양한 크기의 모델 지원 (단일 GPU 메모리를 넘는 모델 포함)
- 결과: 같은 수준의 latency에서 FasterTransformer, Orca 대비 **throughput 2~4배 향상**, 모델 정확도에는 영향 없음
- 시퀀스가 길수록, 모델이 클수록, 디코딩 알고리즘이 복잡할수록 개선 폭이 더 큼

### 6. Contributions
1. LLM 서빙에서의 메모리 할당 문제를 규명하고, 그것이 서빙 성능에 미치는 영향을 정량화
2. 비연속 paged 메모리에 저장된 KV cache 위에서 동작하는 attention 알고리즘 **PagedAttention** 제안
3. PagedAttention 기반 분산 LLM 서빙 엔진 **vLLM** 설계·구현
4. 다양한 시나리오에서 vLLM이 FasterTransformer, Orca보다 크게 앞선다는 것을 실험으로 입증

### 7. 정리 & 생각해볼 점
- 핵심 통찰: LLM 서빙의 병목은 연산이 아니라 **KV cache 메모리 관리**이고, 이는 OS가 오래전에 페이징으로 해결한 **메모리 단편화** 문제와 구조가 같다. 시스템 분야의 고전적인 아이디어를 LLM 서빙에 옮겨온 점이 인상적
- 본문에서 확인하고 싶은 질문
  - 블록 크기는 어떻게 정할까? (작으면 단편화는 줄지만 관리·커널 오버헤드가 늘고, 크면 반대)
  - 비연속 메모리에서 attention을 계산하면 커널 성능이 얼마나 떨어질까?
  - 메모리가 부족할 때 어떤 요청을 선점하고, 밀려난 요청의 KV cache는 어떻게 처리할까?
  - beam search처럼 여러 시퀀스가 공유하는 블록에 새 토큰을 써야 할 때는 어떻게 할까? (OS의 copy-on-write와 비슷할지)

---

### References
- Kommineni, V. K., König-Ries, B., & Samuel, S. (2024). *From human experts to machines: An LLM supported approach to ontology and knowledge graph construction.* arXiv:2403.08345. https://arxiv.org/abs/2403.08345
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP '23. https://arxiv.org/abs/2309.06180
