-- silki-AI 로컬 테스트용 더미 메뉴 데이터
--
-- 이 테이블은 원래 Spring(풀스택)이 소유합니다.
-- AI 서비스는 읽기만 하므로, 로컬 테스트에서는 여기서 직접 만들어 씁니다.
--
-- 컬럼 이름과 값은 silki_ai/pgvector_store.py 의 SourceMenu 와 정확히 일치해야 합니다.
--   temperature : ice | hot
--   sweetness   : low | medium | high
--   caffeine    : none | low | normal
-- 다른 값(예: '차가움')을 넣으면 속성 필터가 전혀 걸리지 않습니다.

DROP TABLE IF EXISTS public.menus;

CREATE TABLE public.menus (
    store_id     TEXT    NOT NULL,
    menu_id      TEXT    NOT NULL,
    name         TEXT    NOT NULL,
    description  TEXT,
    category     TEXT,
    temperature  TEXT,
    sweetness    TEXT,
    caffeine     TEXT,
    flavor_tags  TEXT[]  NOT NULL DEFAULT '{}',
    is_available BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY (store_id, menu_id)
);

INSERT INTO public.menus
    (store_id, menu_id, name, description, category, temperature, sweetness, caffeine, flavor_tags, is_available)
VALUES
-- ── 커피 ─────────────────────────────────────────────────────────────
('store-1', '1',  '아이스 아메리카노', '진한 에스프레소에 물과 얼음을 넣은 시원한 커피',
 'coffee', 'ice', 'low',    'normal', ARRAY['bitter','clean'],            TRUE),
('store-1', '2',  '따뜻한 아메리카노', '에스프레소에 뜨거운 물을 더한 담백한 커피',
 'coffee', 'hot', 'low',    'normal', ARRAY['bitter','clean'],            TRUE),
('store-1', '3',  '아이스 카페라떼', '에스프레소에 차가운 우유를 넣어 부드러운 커피',
 'coffee', 'ice', 'medium', 'normal', ARRAY['milky','soft'],              TRUE),
('store-1', '4',  '따뜻한 카페라떼', '에스프레소와 스팀 우유가 어우러진 부드러운 커피',
 'coffee', 'hot', 'medium', 'normal', ARRAY['milky','soft'],              TRUE),
('store-1', '5',  '바닐라 라떼', '바닐라 시럽을 넣어 달콤하고 부드러운 우유 커피',
 'coffee', 'ice', 'high',   'normal', ARRAY['vanilla','sweet','milky'],   TRUE),
('store-1', '6',  '카라멜 마키아토', '카라멜 시럽과 우유 거품을 올린 달달한 커피',
 'coffee', 'ice', 'high',   'normal', ARRAY['caramel','sweet','milky'],   TRUE),
('store-1', '7',  '카페 모카', '초콜릿 소스를 넣어 진하고 달콤한 커피',
 'coffee', 'hot', 'high',   'normal', ARRAY['chocolate','sweet'],         TRUE),
('store-1', '8',  '디카페인 아메리카노', '카페인을 제거한 원두로 내린 부담 없는 커피',
 'coffee', 'hot', 'low',    'none',   ARRAY['bitter','clean'],            TRUE),
('store-1', '9',  '디카페인 카페라떼', '카페인 없는 원두와 우유로 만든 순한 라떼',
 'coffee', 'hot', 'medium', 'none',   ARRAY['milky','soft'],              TRUE),
('store-1', '10', '콜드브루', '찬물로 오래 우려낸 부드럽고 진한 커피',
 'coffee', 'ice', 'low',    'normal', ARRAY['clean','nutty'],             TRUE),

-- ── 차 ───────────────────────────────────────────────────────────────
('store-1', '11', '아이스 녹차', '깔끔하고 은은한 향의 시원한 녹차',
 'tea',    'ice', 'low',    'low',    ARRAY['grassy','clean'],            TRUE),
('store-1', '12', '따뜻한 캐모마일', '카페인 없이 편안한 허브차',
 'tea',    'hot', 'low',    'none',   ARRAY['herbal','floral'],           TRUE),
('store-1', '13', '흑당 밀크티', '흑당 시럽과 홍차, 우유를 섞은 진하고 단 음료',
 'tea',    'ice', 'high',   'low',    ARRAY['sweet','milky','caramel'],   TRUE),
('store-1', '14', '복숭아 아이스티', '상큼한 복숭아 향이 나는 시원한 홍차',
 'tea',    'ice', 'high',   'low',    ARRAY['fruity','sweet'],            TRUE),
('store-1', '15', '제로 복숭아 아이스티', '설탕을 넣지 않은 무가당 복숭아 아이스티',
 'tea',    'ice', 'low',    'low',    ARRAY['fruity','clean'],            TRUE),

-- ── 에이드 · 스무디 · 기타 ────────────────────────────────────────────
('store-1', '16', '자몽 에이드', '상큼하고 새콤한 자몽 탄산 음료',
 'ade',       'ice', 'high',   'none', ARRAY['citrus','fruity','sweet'],  TRUE),
('store-1', '17', '딸기 스무디', '생딸기를 갈아 만든 달콤하고 시원한 음료',
 'smoothie',  'ice', 'high',   'none', ARRAY['fruity','sweet'],           TRUE),
('store-1', '18', '초코 프라페', '초콜릿과 얼음을 갈아 만든 진한 디저트 음료',
 'smoothie',  'ice', 'high',   'low',  ARRAY['chocolate','sweet'],        TRUE),
('store-1', '19', '따뜻한 우유', '데운 우유만 담은 카페인 없는 순한 음료',
 'other',     'hot', 'low',    'none', ARRAY['milky','soft'],             TRUE),

-- 품절 메뉴: 검색 결과에서 빠지는지 확인하는 용도
('store-1', '20', '한정판 흑임자 라떼', '고소한 흑임자를 넣은 계절 한정 라떼',
 'coffee',    'ice', 'medium', 'normal', ARRAY['nutty','milky'],          FALSE),

-- 다른 매장 메뉴: store_id 격리가 되는지 확인하는 용도
('store-2', '1',  '아이스 아메리카노', '다른 매장의 아메리카노',
 'coffee',    'ice', 'low',    'normal', ARRAY['bitter'],                 TRUE);
