# data/ — Sliding Stage OPM Repeatability 실측 데이터 (로컬 전용)

## 이 Tool이 쓰는 데이터
Root 또는 Recipe 폴더를 고른다. Recipe는 이름에 `Nmm`(예: `25mm`, `10mm`)이 들어간 폴더다.
```
<Root>/
└─ (중간 폴더 0~2단계 허용)
   └─ <이름에 Nmm 포함>/              ← Recipe = 스캔 범위
      ├─ <Repeat 폴더>/               ← Repeat 1회 (폴더 이름 문자열 정렬 = Repeat 순서)
      │  ├─ <prefix>.csv              ← 메타 (Lot ID, Sample ID, Recipe ID)
      │  ├─ <prefix>_NNNN_Height.tiff ← Height 라인 프로파일
      │  ├─ <prefix>_NNNN_Z Drive.tiff
      │  └─ Info/<prefix>_Info.csv    ← Point → Position 매핑
      └─ Capture/, Debug/, Info/, Log/ ← Repeat로 보지 않음
```
분석 보조 엑셀·피치 파일 같은 참고 자료도 여기에 둘 수 있다(커밋 금지).

## 보관 규칙 (2026-11-26 결정)
- 이 폴더의 데이터는 **로컬 전용**이다. git에 커밋하지 않는다. `.gitignore`가 `/data/*`를 무시하고 이 `README.md`만 추적한다.
  측정 파일에는 장비·고객 정보가 들어 있을 수 있다. 공유가 필요하면 git 대신 사내 자료실을 쓴다.
- worktree(`Pass\worktrees\<번호>__<브랜치>`)에는 `data/`가 없다(README만 있음).
  worktree에서 확인할 때는 앱의 열기 대화상자로 main 체크아웃(`Pass\repos\<이 저장소>\data`)의 파일을 고른다.
  `data/`를 기준으로 하는 테스트는 main 체크아웃에서 돌리거나, 필요한 파일만 worktree의 `data/`에 복사해 쓴다(복사본도 커밋 금지).
