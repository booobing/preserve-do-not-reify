# Charter — 두 번째 데이터셋 v1, Phase 0: 비용 스모크 (사전등록)

작성 2026-11-04. 두 번째 데이터셋의 판정 결과는 아직 하나도 관측되지 않았다.

## 0. 배경과 사용자 결정

- 논문 `papers/preserve_vs_reify/`의 실데이터는 WD50K(100) 하나다(한계 (i)). 외부 피드백도 "기존 공개 모델에 보존 입력과 reified 입력을 넣고, WD50K 계열에 JF17K나 WikiPeople 중 하나를 더하라"고 했다.
- 사용자 결정 (2026-11-04): "KDD 먼저 하고 스모크로 비용 재본 뒤 정하자, 물론 EAAI는 수시라서 같이 준비할수 있으면 그러는게 나음 EAAI 먼저 낼 수도 있어서".
  - 1순위 투고처 KDD 2027 연구 트랙 Cycle 2(2027년 2월, 정확한 날짜는 아직 공지 전). EAAI 준비를 병행한다.
  - 사용자의 직접 지시이므로 이 작업에 한해 Clarification Debt 정지(132.5)를 해제한 것으로 기록한다.
- 이 문서는 **Phase 0(비용 측정)만** 동결한다. 데이터셋·arm·예산·판정 규칙은 Phase 0 결과를 보고 사용자가 고른 뒤 **판정 실행 전에** addendum으로 동결한다(Phase 1).

Ambiguity **MEDIUM** — 데이터셋 선택을 비용 측정 뒤로 미룬다. Phase 0은 성능 지표를 읽지 않으므로 선택이 결과의 영향을 받지 않는다.
Difficulty **Complex** — 실행기 옵션 추가, GPU 스모크 25회, 이후 장시간 판정 실행.

## 1. 후보 (StarE 원본 코드가 그대로 받는 데이터셋)

| 데이터셋 | StarE 설정 | 알려진 사실 (StarE README·논문, 측정 아님) | 우려 |
|---|---|---|---|
| `jf17k` (정리판) | `CLEANED_DATASET True` → `data/clean/jf17k` | 원본은 test의 약 44.5%가 train과 (s, r, o)를 공유, 정리 뒤 StarE MRR 0.574 → 0.376 (StarE 논문 4.1절) | 정리판이 그 정리본인지 Phase 0에서 겹침 수로 확인한다 |
| `wikipeople` | `CLEANED_DATASET False`, `MAX_QPAIRS 7`, README 예산 500 epoch | 한정쌍이 있는 사실 2.6% | 차이가 드러나기 어려운 자리 |
| `wd50k_66` | 기본 설정 | 49,167문장, 한정쌍 64.5% | WD50K 계열이라 "다른 데이터셋"으로 안 볼 수 있음 |
| `wd50k_33` | 기본 설정 | 102,107문장, 한정쌍 31.2% | 같음 |
| `wd50k` (전체) | 기본 설정 | 236,507문장, 한정쌍 13.6%, StarE main MRR 0.349 | 같음, 가장 큼 |

JF17K 원본(누수판)은 Phase 0 후보에서 뺀다. 같은 크기라 비용은 정리판으로 갈음되고, 누수가 알려진 판으로 판정할 이유가 없다.

## 2. Phase 0 절차 (동결)

- arm: Study 2·3의 판정 arm 다섯 개 — `hyper`(StarE 원본 그래프), `reified`, `native_hyper`, `native_reified`, `native_prune`.
- 데이터셋 다섯 개 × arm 다섯 개 = 25회. seed 0.
- **test는 쓰지 않는다**: `--use-test` 없이 실행(그래프 = train, 평가 = valid).
- 명령 형태: `--epochs 1 --eval-every 1 --chunk 1 --max-steps-per-epoch 300 --eval-limit 1000 --step-sleep-ms 150 --device cuda`.
- 잴 것:
  - 데이터 적재 시간, step당 시간(휴지 포함·제외), epoch당 step 수(sampler key 수 ÷ batch 128) → epoch당 시간과 실행당 시간(401 epoch, WikiPeople은 500도 함께) 외삽
  - 평가 질의당 시간 → 전체 test 평가 시간 외삽
  - peak VRAM, 파라미터 수
  - 데이터 사실: split별 문장 수, 엔티티·관계 수, 한정쌍이 있는 문장 비율, test (s, r, o)가 train(+valid)과 겹치는 문장 수
- **성능 지표(valid MRR 등)는 읽지 않는다.** 300 step 값이라 의미도 없고, 어떤 결정에도 쓰지 않는다. 요약표에는 비용과 데이터 사실만 옮긴다.
- 8 GB GPU에서 메모리 부족으로 실패하면 그것도 결과로 적는다(그 arm은 이 장비에서 불가).
- 운영: 기존 장시간 실행 규칙 그대로(`LONG_RUN.lock`, step 휴지 150 ms). 스모크 동안 다른 python/pytest를 돌리지 않는다.

## 3. Phase 0 뒤의 결정 (사용자)

- 비용표와 데이터 사실을 보고 데이터셋, arm 구성(예: StarE 두 arm만 / 우리 인코더 세 arm까지), 예산을 고른다.
- 제약: KDD Cycle 2 마감 전에 원고 작업 시간이 남아야 하므로 GPU 실행은 2027년 1월 중순까지 끝나야 한다.
- 판정 규칙은 Study 2·3과 같은 형태를 기본으로 하되, Phase 1 addendum에 판정 실행 전 동결한다.

## 4. Non-goals

- 판정 실행, test 지표 관측, 하이퍼파라미터 탐색.
- 두 번째 데이터셋에서의 HAHE 실행.
- 기본 동작(WD50K(100)) 변경: `--dataset` 기본값이면 실행 설정이 이전과 완전히 같아야 한다.

## 5. Touched files

- `src/ontology/stare_bridge/runner.py`: `--dataset` 옵션과 데이터셋별 StarE 설정(README 그대로). 기본 `wd50k_100`은 설정을 하나도 덮어쓰지 않는다.
- `tests/test_stare_bridge.py`: 기본값 불변과 데이터셋 설정 표를 확인하는 테스트.
- `.harness/scripts/second_dataset_smoke.py`: 스모크 25회 실행과 비용·데이터 사실 요약.
- 산출물: `outputs/second_dataset_v1/smoke/`.
- 이 charter, `docs/charter.md` addendum, `docs/checkpoints.md`, 이벤트 로그.

## 6. Checkpoints

`charter_frozen` → `runner_dataset_option`(테스트 + Ruff, 기본값 불변 확인) → `smoke`(25회) → `cost_table`(이 문서 §7 addendum) → `user_decision` → Phase 1 charter addendum.

## 7. Rollback

옵션 제거(기본값이면 동작 불변이므로 기존 실행·산출물에 영향 없음), 스모크 산출물 삭제.

## 8. Addendum — Phase 0 결과 (2026-11-04, §6의 `cost_table` 항목)

§6이 말한 "§7 addendum"은 §7이 Rollback이라 이 절로 적는다. 25회 모두 exit 0. 성능 지표는 읽지 않았다. 원자료: `outputs/second_dataset_v1/smoke/{data_facts.json, cost_table.json, cost_table.md}`.

데이터 사실 (StarE 적재기가 돌려준 값):

| 데이터셋 | train / valid / test | 문장 | 한정쌍 있는 문장 | 엔티티 / 관계 | test (s, r, o)가 train·valid에 있음 |
|---|---|---|---|---|---|
| jf17k (정리판) | 49,120 / 12,280 / 17,635 | 79,035 | 24,484 (31.0%) | 25,093 / 494 | 0 |
| wikipeople | 294,439 / 37,715 / 37,712 | 369,866 | 9,482 (2.6%) | 34,826 / 179 | 1,332 (3.5%) |
| wd50k_66 | 35,968 / 5,154 / 8,045 | 49,167 | 31,696 (64.5%) | 27,347 / 404 | 0 |
| wd50k_33 | 73,406 / 10,568 / 18,133 | 102,107 | 31,866 (31.2%) | 38,124 / 475 | 0 |
| wd50k | 166,435 / 23,913 / 46,159 | 236,507 | 32,167 (13.6%) | 47,156 / 532 | 0 |

- jf17k 정리판의 겹침 0은 §1의 우려(정리판이 그 정리본인지)를 해소한다.

비용 (5 seed, arm 다섯 개 합; 실행당 시간 = 401 epoch 외삽, 휴지 150 ms 포함; 원표는 `cost_table.md`):

| 데이터셋 | 실행당 시간 h (hyper / reified / native_hyper / native_reified / native_prune) | seed당 합 | 5 seed 합 | StarE 두 arm만 | 우리 세 arm만 |
|---|---|---|---|---|---|
| jf17k | 10.39 / 11.49 / 9.08 / 12.23 / 9.05 | 52.24 | 261.2 h (10.9일) | 109.4 h | 151.8 h |
| wd50k_66 | 16.19 / 15.40 / 12.91 / 16.26 / 12.70 | 73.46 | 367.3 h (15.3일) | 158.0 h | 209.4 h |
| wd50k_33 | 31.31 / 32.84 / 25.89 / 36.80 / 24.66 | 151.50 | 757.5 h (31.6일) | 320.8 h | 436.8 h |
| wd50k | 70.17 / 106.96 / 59.43 / 437.09 / 54.60 | 728.25 | 3,641 h | 885.7 h | 2,755.6 h |
| wikipeople (500 epoch) | 144.49 / 1,839.16 / 447.11 / 3,171.02 / 343.30 | 5,945.08 | 29,725 h | 9,918 h | 19,807 h |

- 이 장비 GPU는 RTX 3060 Ti 8,192 MiB다. peak VRAM(`torch.cuda.max_memory_allocated`, MiB)이 8,192를 넘은 다섯 arm — wikipeople native_hyper 8,407, native_prune 8,326, reified 10,020, native_reified 18,790, wd50k native_reified 11,706 — 만 step당 1.60–14.64 s였고, 나머지 20개는 0.25–0.73 s였다. 장치 메모리를 넘은 할당이 공유 시스템 메모리로 넘어간 것으로 보이며(Windows 드라이버 동작, 원인 측정은 안 함), 이 다섯 arm은 이 장비에서 판정 실행이 불가능하다고 본다.
- 마감 제약(§3: GPU 실행 2027-01-15 전 완료)까지 남은 벽시계 시간은 약 1,728 h다. 리셋·업데이트 중단을 감안하면 실제로 쓸 수 있는 시간은 더 적다.
- 외삽 가정: 300 step 평균 step 시간이 전체 epoch에 그대로 적용되고, 평가는 10 epoch마다 test 크기 질의로 한다고 본 상한 쪽 추정이다.

## 9. Addendum — Phase 1 판정 설계 (2026-11-05 동결, 판정 실행 전)

사용자 결정 (2026-11-05): "JF17K로 하면 되겠네" — §8에서 제안한 JF17K 정리판, arm 다섯 개, seed 다섯 개를 그대로 쓴다. WD50K(66) 추가는 고르지 않았다.

- 데이터: `jf17k`, `CLEANED_DATASET True` → `third_party/StarE/data/clean/jf17k` (StarE commit `b294b9e2`). sha256(CRLF→LF 정규화, `upstream.sha256_of`): `train.txt` `c9fc2a43fdca66f7bff8fec254c66d184bba03a5ee9492c4ceebfb45bac6493f` (61,400줄), `test.txt` `2e5d590c8878b3f1dd36baffb1ccd00ed96d277d9d5d159ffc819865ef24c0bf` (17,635줄).
  - StarE 적재기는 train의 20%를 python `random`으로 떼어 valid로 쓴다. runner가 적재 전에 seed를 고정하므로 seed마다 결정적이고, `--use-test`에서는 그래프와 학습이 train+valid 전체(61,400문장)를 쓰므로 판정 대상인 test 평가는 이 분할의 영향을 받지 않는다.
  - StarE README의 JF17K 명령은 `CLEANED_DATASET False`(원본)다. 원본은 test의 (s, r, o)가 train과 겹치는 누수가 있어(§1) 정리판을 쓴다. README와 다른 설정은 이것 하나이고, 나머지는 WD50K(100) 판정과 같은 StarE 기본 설정이다.
- arm: `hyper`, `reified`, `native_hyper`, `native_reified`, `native_prune` — Study 2·3과 같은 구현과 하이퍼파라미터.
- 예산: seed 1–5, 401 epoch, 10 epoch마다 test 평가, chunk 5, step 휴지 150 ms, `--use-test --resume`. seed 우선 순서(seed 1의 다섯 arm → seed 2 …).
- 실행 명령:
  `powershell -File .harness/scripts/run_stare_judged.ps1 -Detach -Dataset jf17k -Arms hyper,reified,native_hyper,native_reified,native_prune -OutRoot outputs\second_dataset_v1\judged_jf17k`
- 판정 (모두 양측, Study 2·3과 같은 규칙): 각 arm의 마지막 epoch(401) test 평가에서 MRR과 Hits@10이 둘 다 엄격히 높은 seed가 5개 중 4개 이상이면 그 arm이 이긴다. 아니면 `no_consistent_order`. 동률은 승이 아니다.
  - K1 `hyper` vs `reified` (StarE 백본, Study 2 대응): `judge_stare_input_representation.py --root outputs/second_dataset_v1/judged_jf17k --no-reproduction`
  - K2 `native_hyper` vs `native_reified` (Study 3 J1 대응): 같은 명령에 `--base native_hyper --other native_reified`
  - K3 `native_hyper` vs `native_prune` (Study 3 J2 대응): 같은 명령에 `--base native_hyper --other native_prune`
- 보고만 하고 판정하지 않는 것: 평균과 paired 차이의 CI, best-on-test, subject/object 예측 분리, 학습 곡선.
- StarE 논문값 대조(reproduction check)는 하지 않는다. StarE가 공개한 JF17K 수치는 원본(누수판) 기준이고, §1에 옮긴 정리판 수치는 이 저장소에서 출처를 다시 확인하지 못했다.
- 사전 예상(판정에 쓰지 않음): JF17K는 한정쌍 있는 문장이 31.0%로 WD50K(100)(100%)보다 훨씬 적어, 보존과 reification의 차이가 WD50K(100)보다 작을 것으로 본다. 결과는 어느 쪽이든 그대로 논문에 넣는다.
  - 세 판정이 WD50K(100)과 같은 방향이면 주장 범위를 "두 데이터셋(Wikidata 계열, Freebase 계열)"으로 넓힌다.
  - `no_consistent_order`나 반대 방향이면 그대로 보고하고 주장 범위를 WD50K(100)과 한정쌍 밀도 조건으로 좁힌다. 예산이나 하이퍼파라미터를 바꿔 다시 돌리지 않는다.
- 비용 정정: §8은 train만으로 잰 step 수에서 외삽했다. 판정 실행은 train+valid로 학습하므로 JF17K의 학습 시간이 1.25배(61,400 / 49,120)가 되어, 5 seed 합은 약 325 h(13.5일)로 본다. 다른 후보는 1.13–1.14배다.
- 마감: 2027-01-15까지 다섯 seed가 끝나지 않으면 판정하지 않고, 끝난 seed까지 `--partial` 표로만 보고한다.
- 운영: 기존 장시간 실행 규칙(`LONG_RUN.lock`, GPU guard: 전력 한도가 160 W를 넘거나 SM 클럭이 15초 간격으로 두 번 연속 1,450 MHz를 넘으면 중단, 리셋 뒤 같은 명령으로 재개). Windows 업데이트 일시 중지는 2026-11-25 02:10 UTC에 끝난다. 실행이 그보다 길어지면 사용자에게 연장을 요청한다.
- Non-goals: JF17K에서의 HAHE 실행, 하이퍼파라미터 탐색, 원본 JF17K, WD50K(66).
- Touched files (Phase 1): `.harness/scripts/run_stare_judged.ps1`(`-Dataset`; 기본값이면 명령이 이전과 같음), `.harness/scripts/judge_stare_input_representation.py`(`--no-reproduction`), `tests/test_stare_judged.py`(테스트 1개), `outputs/second_dataset_v1/judged_jf17k/`.

## 10. Addendum — 판정 전 관측 기록 (2026-11-18)

- 판정 실행은 2026-11-10 사용자 요청으로 중지된 상태다(`driver.log`). `hyper`, `reified`, `native_hyper`는 seed 1·2가 401 epoch까지 끝났고, seed 3–5는 시작 전이다.
- 2026-11-18 온톨로지 검색 v11(`docs/charter-ontology-rag-system-v11.md`)이 이 실행의 **`native_hyper` seed 1 체크포인트**(`judged_jf17k/native_hyper/seed_1/state.pt`)를 읽기 전용으로 썼다. 체크포인트를 복원하는 확인 과정에서 StarE 평가 루프가 그 seed의 JF17K test 지표를 로그(`outputs/ontology_rag_system_v11/head/head_run.log`)에 찍었다. 지표는 count, MR, MRR, Hits@1/3/5/10으로, 목적어 예측, 주어 예측, 전체 세 묶음이다. 작업자(Claude)가 그 로그 끝부분을 출력하면서 일부(Hits@1/3/5/10 한 묶음)를 읽었다.
- 따라서 **§9의 판정(K1–K3)은 "판정 전 test 지표 무관측"이 아니다.** 관측 범위는 다섯 arm 중 `native_hyper` 한 arm, 다섯 seed 중 seed 1뿐이다. 다른 arm의 값은 보지 않았으므로 arm 간 우열(K1–K3의 승패)은 관측되지 않았다.
- 이 관측으로 바뀐 것은 없다. §9의 arm, seed, 예산, 판정 규칙은 2026-11-05에 동결된 그대로이고, 이 관측 뒤에 바꾸지 않는다.
- 이 실행의 결과 문서에는 이 절을 인용해 위 사실을 그대로 적는다.
- 경위와 재발 방지: `docs/rca-ontology-v11-metric-print.md`.
- 정정 (2026-11-28): 위 첫 항목은 끝난 실행을 6개로 적었지만 실제로는 8개다. seed 1은 다섯 arm이 모두 끝났고, seed 2는 `hyper`, `reified`, `native_hyper`가 끝났다(각 `summary.json`의 `epochs_done` 401). `native_reified` seed 2는 진행 중에 중지됐다(`driver.log`, 2026-11-10 00:26). 지표는 읽지 않았다.
