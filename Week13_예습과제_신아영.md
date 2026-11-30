# Week13 예습과제 — 신아영

## 1. [PagedAttention] Efficient Memory Management for Large Language Model Serving with PagedAttention (전체 리뷰)

- **논문:** Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.

### 1. Introduction

#### 연구 배경
- LLM 서비스는 요청이 들어올 때마다 토큰을 하나씩 생성한다. 여러 사용자 요청을 한 번에 처리하면 GPU 활용도를 높일 수 있지만, 동시에 처리하는 요청 수(batch size)는 GPU 메모리에 크게 제한된다.
- 추론 중 이전 토큰의 Key와 Value를 다시 계산하지 않으려고 저장하는 **KV cache**가 특히 큰 비중을 차지한다. 예를 들어 논문의 Figure 1에서는 13B 모델을 A100 40GB에서 서비스할 때 모델 파라미터가 약 65%, KV cache가 약 30%의 메모리를 차지한다고 설명한다.
- 문제는 요청마다 입력 길이와 최종 출력 길이가 다르고, 생성할 토큰 수도 미리 알 수 없다는 점이다. 따라서 KV cache를 연속된 메모리 공간에 미리 크게 확보하면 실제 사용하지 않는 공간이 많이 남는다.

#### 기존 방법의 한계
- **Internal fragmentation:** 최대 길이에 맞춰 확보한 공간 중 실제로 쓰지 않는 부분이 발생한다.
- **External fragmentation:** 요청마다 크기가 다른 연속 공간을 할당하고 해제하면서 빈 메모리가 조각나, 총 여유 공간이 있어도 새 요청을 담기 어려워질 수 있다.
- **중복 저장:** Parallel sampling이나 beam search에서 여러 출력이 같은 prompt 부분을 공유하더라도, 기존 방식에서는 KV cache를 별도로 보관하는 경우가 있었다.
- 논문 Figure 2에 따르면 비교 대상인 기존 시스템에서는 KV cache를 위해 점유한 공간 중 실제 토큰 상태에 사용되는 비율이 20.4~38.2%에 그쳤다. 결국 GPU 용량 자체보다 **KV cache를 관리하는 방식**이 병목이 될 수 있다는 문제의식이다.

#### Contributions
- 운영체제의 가상 메모리와 페이징에서 아이디어를 가져온 **PagedAttention**을 제안한다.
- KV cache를 고정 크기 블록으로 나눠 연속되지 않은 물리 메모리에도 저장할 수 있게 하고, 이를 관리하는 **vLLM** 서빙 시스템을 구현한다.
- KV cache 블록을 요청과 여러 생성 시퀀스 사이에서 공유하며, 필요할 때만 복사하는 **Copy-on-Write**를 지원한다.
- 실험에서 기존 서빙 시스템 대비 유사한 지연시간 수준에서 처리량을 대체로 **2~4배 개선**했다고 보고한다.

### 2. Related Work / Background

#### LLM 추론 과정과 KV cache
- Autoregressive 모델은 이전 토큰들을 바탕으로 다음 토큰의 확률을 계산한다. Prompt를 한 번에 처리하는 단계(prefill)와, 이후 토큰을 순차적으로 생성하는 단계(decoding)로 구분된다.
- Decoding에서 이전 토큰의 K, V를 매번 다시 계산하는 대신 저장하는 것이 KV cache이다. 생성 토큰이 추가될 때마다 KV cache도 커지므로 메모리를 유동적으로 관리할 필요가 있다.
- 기존의 iteration-level scheduling은 매 생성 단계마다 새 요청을 받아들이거나 완료된 요청을 제외할 수 있도록 해 주었다. 그러나 스케줄링을 잘해도 KV cache가 GPU 메모리를 낭비한다면 충분히 많은 요청을 함께 처리할 수 없다.

#### 연구의 위치
- FasterTransformer는 커널 최적화에, Orca는 반복 단계 단위의 스케줄링에 주로 초점을 둔다. 이 논문의 핵심은 **KV cache의 메모리 할당과 공유**를 효율화하는 것이다. 따라서 스케줄링 최적화와 메모리 최적화는 서로 보완적이다.

### 3. 제안 방법론

#### Main Idea: PagedAttention
- 운영체제에서는 프로그램이 연속된 메모리를 쓰는 것처럼 보여도 실제 물리 메모리는 여러 페이지로 나뉘어 있을 수 있다. PagedAttention도 비슷하게, 한 요청의 KV cache를 **Logical KV Block**으로 나누고 각 블록을 GPU의 **Physical KV Block**에 연결한다.
- 이 대응 관계를 **Block Table**에 기록한다. 따라서 논리적으로 이어지는 토큰의 K, V가 실제로는 떨어진 메모리 위치에 저장되어도 attention 계산이 가능하다(Figures 5~7).
- 블록 크기는 고정되어 있고 토큰 생성에 따라 필요한 블록만 추가 할당한다. 최대 출력 길이만큼 처음부터 메모리를 예약할 필요가 없다. 낭비되는 공간은 주로 마지막 블록의 남는 부분으로 제한된다.

#### vLLM 시스템
- **Scheduler:** 어떤 요청을 이번 iteration에서 실행할지 결정한다.
- **KV Cache Manager:** 논리 블록과 물리 블록 사이의 매핑, 할당과 해제, 공유 상태를 관리한다.
- **GPU Workers / PagedAttention Kernel:** 블록 테이블을 참조해 필요한 K, V를 읽어 attention을 계산한다.
- 요청이 끝나면 사용한 블록을 해제해 다른 요청에 재사용한다. 메모리가 부족할 때는 요청을 선점하고, CPU 메모리로 옮기는 swapping 또는 KV cache를 다시 계산하는 recomputation을 사용할 수 있다.

#### 블록 공유와 Copy-on-Write
- 같은 prompt로 여러 답변을 만드는 **parallel sampling**에서는 공통 prompt의 KV cache 블록을 공유할 수 있다(Figure 8).
- 두 시퀀스가 공유 중인 블록에 서로 다른 새 토큰을 기록해야 할 때만 해당 블록을 복사한다. 이를 Copy-on-Write라고 한다.
- **Beam search**에서도 여러 후보 시퀀스가 공유하는 앞부분의 블록을 유지하고 갈라지는 부분만 따로 관리한다(Figure 9). 같은 내용을 여러 번 저장하는 비용이 줄어든다.
- 반복되는 system prompt처럼 요청 간 공통 prefix도 공유할 수 있다(Figure 10).

#### 설계상 Trade-off
- 블록 크기가 너무 작으면 블록을 읽고 관리하는 오버헤드가 커지고, 너무 크면 마지막 블록에 남는 공간 때문에 메모리 낭비가 커진다.
- 논문은 다양한 워크로드에서 비교한 뒤 기본 블록 크기를 **16토큰**으로 설정했다(§7.2).

### 4. 실험 및 결과

#### 실험 설정 (§6.1)
- **모델:** OPT 13B·66B·175B 및 LLaMA 13B.
- **환경:** NVIDIA A100 기반, 모델 크기에 따라 1/4/8 GPU 사용.
- **워크로드:** ShareGPT와 Alpaca의 입력·출력 길이 분포를 이용해 요청 도착을 모의한 실험.
- **Baseline:** FasterTransformer, Orca (Max / Pow2 / Oracle).
- **평가:** 요청 유입률이 증가할 때 normalized latency(출력 토큰당 평균 지연시간)가 급증하지 않고 얼마나 많은 요청을 처리할 수 있는지 관찰한다. Orca (Oracle)는 미래 출력 길이를 미리 안다고 가정한 비현실적인 상한 비교 대상이라는 점도 중요하다.

#### 주요 실험 결과
- **기본 생성(Figures 12~13):** ShareGPT에서 vLLM은 Orca (Oracle)보다 **1.7~2.7배**, Orca (Max)보다 **2.7~8배** 높은 요청률을 비슷한 지연시간에서 처리했다. OPT-13B의 평균 동시 처리 요청 수는 Orca (Oracle)보다 2.2배, Orca (Max)보다 4.3배였다.
- **Parallel sampling / Beam search (Figures 14~15):** 공통 KV 블록을 공유할 수 있는 출력이 많을수록 효과가 커졌다. Alpaca 실험에서 블록 공유에 따른 메모리 절감률은 parallel sampling **6.1~9.8%**, beam search **37.6~55.2%**였다. 특히 beam search에서는 후보 간 앞부분이 길게 공유될 수 있다는 점을 확인할 수 있다.
- **Shared prefix (Figure 16):** 번역 프롬프트를 공유할 때 Orca (Oracle) 대비 1-shot 예시에서 **1.67배**, 5-shot 예시에서 **3.58배** 높은 처리량을 보였다. 중복 prefix가 길어질수록 공유의 효과가 커졌다.
- **Chatbot (Figure 17):** 긴 대화 기록을 포함한 챗봇 워크로드에서는 비교한 Orca 방식보다 약 **2배** 높은 요청률을 유지했다.
- **Ablation (Figure 18):** PagedAttention 커널 자체는 블록 테이블 조회 등의 이유로 FasterTransformer attention 커널보다 **20~26% 느릴 수 있다**. 하지만 KV cache 메모리 절감으로 더 많은 요청을 배치에 넣을 수 있어 **전체 서빙 처리량**에서는 vLLM이 앞선다. 즉, 개별 연산 속도와 시스템 전체 처리량을 구분해야 한다.
- **블록 크기·선점 (Figures 18~19):** 블록 크기가 너무 작거나 크면 각각 관리 비용과 fragmentation 문제가 커진다. Swapping과 recomputation의 유불리도 블록 크기와 메모리 전송 비용에 따라 달라졌다.

### 5. 결론 및 배운 점

- 이 논문을 읽으면서 LLM 서비스의 속도가 모델 자체의 연산 성능만으로 결정되는 것은 아니라는 걸 알게 됐다. 특히 출력 길이를 미리 알 수 없다는 생성 모델의 특성이 단순한 메모리 할당 방식과 만나 큰 낭비를 만든다는 점이 흥미로웠다.
- PagedAttention은 새로운 추론 능력을 학습시키는 방법이 아니라 **같은 모델과 답변 품질을 유지하면서 더 많은 요청을 효율적으로 처리하기 위한 시스템 기술**이라는 점에서 이전에 읽었던 CoT·RAG 논문과 접근이 달랐다.
- 가장 인상 깊었던 결과는 개별 attention 커널의 실행 시간이 약간 늘어도 전체 서비스의 처리량은 오히려 크게 개선될 수 있다는 부분이다. 실제 시스템에서는 한 연산의 속도보다 메모리 효율과 동시 처리량을 같이 봐야 한다고 느꼈다.
- 다만 개선 폭은 요청 길이, 모델 크기, batch 구성, 디코딩 방법에 따라 달라졌다. 논문에서도 GPU 메모리가 충분하고 시퀀스가 짧은 조건에서는 다른 방식과의 차이가 작아질 수 있음을 설명한다. 따라서 모든 환경에서 똑같이 2~4배 빨라진다고 받아들이기보다, 어떤 워크로드에서 효과가 큰지 확인하는 것이 중요해 보인다.

#### 토의해 볼 질문
- KV cache 메모리가 충분한 GPU에서도 PagedAttention의 관리 오버헤드를 감수할 만큼 이점이 있을까?
- 실서비스에서 지연시간과 처리량 중 무엇을 우선해야 하며, PagedAttention의 블록 크기나 요청 스케줄링을 어떻게 조절하면 좋을까?

---

## 2. [Semi-automation] From human experts to machines: An LLM supported approach to ontology and knowledge graph construction (Introduction 리뷰)

- **논문:** Vamsi Krishna Kommineni, Birgitta König-Ries, Sheeba Samuel, *From human experts to machines: An LLM supported approach to ontology and knowledge graph construction*, arXiv:2403.08345 (2024).
- **읽은 범위:** Abstract 및 §1 Introduction.

### 1. Introduction

#### 연구 분야
- **Ontology(온톨로지)**는 특정 분야에서 어떤 개념과 관계가 존재하는지 정의하는 지식 구조이고, **Knowledge Graph(KG)**는 이 구조를 바탕으로 실제 개체와 관계를 연결해 정보를 표현하는 방식이다.
- 논문은 이 두 가지를 만드는 과정을 LLM으로 일부 자동화할 수 있는지 다룬다. 기존에는 분야 전문가가 질문을 정리하고, 개념과 관계를 정의하고, 비정형 데이터를 구조화하는 작업을 상당 부분 직접 해야 했다.

#### 기존 연구·실무의 한계
- 온톨로지와 KG를 만들려면 도메인 지식뿐 아니라 데이터 구조화에 대한 기술적 전문성도 필요하다. 관계와 계층을 정하고 정확성과 완전성을 검토해야 해 시간과 인력이 많이 든다.
- 실제로 활용할 수 있는 KG를 만들려면 단순히 개체를 추출하는 것을 넘어, **어떤 정보를 기록해야 하는지**부터 정해야 한다. 논문은 이를 위해 분야 전문가가 정의하는 **Competency Questions(CQs)**를 소개한다. CQs는 만들어진 지식 구조가 답할 수 있어야 하는 질문이다.

#### 연구 목적과 Contributions
- 저자들은 LLM을 활용해 **CQ 구성 → 온톨로지 생성 → 문서의 정보 추출 → KG 구축** 과정을 반자동화해 전문가의 시간과 노력을 줄이고자 한다.
- 실험 사례는 생물다양성 연구에서 사용한 딥러닝 방법론을 다루는 학술 논문이다. 이 연구 분야에서 모델 구조, 전처리, 하이퍼파라미터 등의 정보를 구조적으로 기록해야 **연구 결과의 재현 가능성**을 확인하기 쉽기 때문이다.
- 핵심 목표는 전문가를 완전히 없애는 것이 아니라, LLM이 반복적인 정보 정리 작업을 지원해 온톨로지와 KG를 만드는 과정을 효율화하는 데 있다.

### 2. 읽고 느낀 점

- 처음에는 KG 구축을 자동화한다는 것이 문서에서 개체와 관계를 추출하는 작업이라고만 생각했다. 그런데 Introduction을 읽어 보니 그보다 앞서 **어떤 질문에 답할 수 있도록 지식을 구조화할지** 정하는 과정이 중요하다는 걸 알게 됐다.
- 특히 딥러닝 연구의 재현 가능성을 위해 데이터, 모델, 학습 설정 등의 정보를 KG로 정리하려는 목적이 흥미로웠다. 논문을 다시 확인할 때마다 모델과 설정을 직접 찾아보는 것보다 이런 정보가 일정한 구조로 연결되어 있으면 비교하거나 재사용하기 편할 것 같다.
- 다만 LLM이 개념이나 관계를 잘못 생성하면 그 오류가 KG 전체에 반영될 수 있다는 점은 걱정된다. 어느 단계까지 자동화할 수 있고 어디에서 전문가가 반드시 검토해야 하는지는 전체 방법론과 실험 결과를 읽어 보고 더 확인하고 싶다.
