-- 여러 곳이 동시에 테이블을 만들려고 할 때 충돌하지 않도록 한 번에 하나만 통과
SELECT pg_advisory_xact_lock(1);

CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT         NOT NULL,
    step      INT          NOT NULL,
    node      TEXT         NOT NULL,
    next_node TEXT,
    status    TEXT         NOT NULL,
    state     JSONB        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (thread_id, step)
);