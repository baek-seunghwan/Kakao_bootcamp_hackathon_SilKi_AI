-- Reference contract for the Spring-owned authoritative menu source.
-- Apply this through Spring/Flyway/Liquibase, not from the AI service.

CREATE TABLE IF NOT EXISTS public.menus (
    store_id TEXT NOT NULL CHECK (btrim(store_id) <> ''),
    menu_id TEXT NOT NULL CHECK (btrim(menu_id) <> ''),
    name TEXT NOT NULL CHECK (btrim(name) <> ''),
    description TEXT NOT NULL DEFAULT '',
    category TEXT NULL CHECK (
        category IS NULL
        OR category IN ('coffee', 'tea', 'ade', 'smoothie', 'dessert')
    ),
    temperature TEXT NULL CHECK (
        temperature IS NULL OR temperature IN ('ice', 'hot')
    ),
    sweetness TEXT NULL CHECK (
        sweetness IS NULL OR sweetness IN ('low', 'medium', 'high')
    ),
    caffeine TEXT NULL CHECK (
        caffeine IS NULL OR caffeine IN ('none', 'low', 'normal')
    ),
    flavor_tags TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[] CHECK (
        flavor_tags <@ ARRAY[
            'chocolate', 'caramel', 'vanilla', 'nutty',
            'fruity', 'citrus', 'mint'
        ]::TEXT[]
    ),
    is_available BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY (store_id, menu_id)
);

CREATE INDEX IF NOT EXISTS menus_store_available_idx
    ON public.menus (store_id, is_available);

COMMENT ON TABLE public.menus IS
    'Spring-owned menu source. The Silki AI database role has SELECT access only.';
