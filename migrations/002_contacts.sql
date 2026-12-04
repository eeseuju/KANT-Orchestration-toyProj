-- 여러 곳이 동시에 테이블을 만들려고 할 때 충돌하지 않도록 한 번에 하나만 통과
SELECT pg_advisory_xact_lock(1);

-- name은 UNIQUE가 아니다. (동명이인 가능성)
CREATE TABLE IF NOT EXISTS contacts (
    id         SERIAL      PRIMARY KEY,
    name       TEXT        NOT NULL,
    email      TEXT        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);