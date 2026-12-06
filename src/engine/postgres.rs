use super::checkpoint::{Checkpoint, Checkpointer};
use super::{Result, Status};
use sqlx::postgres::{PgPool, PgPoolOptions, PgRow};
use sqlx::Row;

// SQL은 글자 상수로 둔다. (sqlx 0.9는 format!으로 만든 SQL 문자열을 막는다.)
const SELECT_LATEST: &str = "SELECT thread_id, step, node, next_node, status, state \
    FROM checkpoints WHERE thread_id = $1 ORDER BY step DESC LIMIT 1";
const SELECT_ALL: &str = "SELECT thread_id, step, node, next_node, status, state \
    FROM checkpoints WHERE thread_id = $1 ORDER BY step";
const SELECT_LATEST_OF_ALL: &str = "SELECT DISTINCT ON (thread_id) thread_id, step, node, next_node, status, state \
    FROM checkpoints ORDER BY thread_id, step DESC";

// 체크포인트를 PostgreSQL에 저장한다. 
#[derive(Clone)]
pub struct PostgresSaver {
    pool: PgPool,
}

impl PostgresSaver {
    pub async fn connect(database_url: &str) -> Result<Self> {
        let pool = PgPoolOptions::new().max_connections(5).connect(database_url).await?;

        // 테이블이 없는 경우 생성
        sqlx::raw_sql(include_str!("../../migrations/001_checkpoints.sql"))
            .execute(&pool)
            .await?;
        Ok(Self { pool })
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }
}

// DB 한 줄(row)을 Checkpoint로 바꾼다.
fn to_checkpoint(row: &PgRow) -> Result<Checkpoint> {
    let step: i32 = row.try_get("step")?;
    let status: String = row.try_get("status")?;
    Ok(Checkpoint {
        thread_id: row.try_get("thread_id")?,
        step: step as u32,
        node: row.try_get("node")?,
        next_node: row.try_get("next_node")?,
        status: Status::parse(&status)?,
        state: row.try_get("state")?,
    })
}

impl Checkpointer for PostgresSaver {
    async fn save(&self, cp: Checkpoint) -> Result<()> {
        sqlx::query(
            "INSERT INTO checkpoints (thread_id, step, node, next_node, status, state) \
            VALUES ($1, $2, $3, $4, $5, $6)",
        )
        .bind(cp.thread_id)
        .bind(cp.step as i32)
        .bind(cp.node)
        .bind(cp.next_node)
        .bind(cp.status.as_str())
        .bind(cp.state)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn load_latest(&self, thread_id: &str) -> Result<Option<Checkpoint>> {
        let row = sqlx::query(SELECT_LATEST)
            .bind(thread_id)
            .fetch_optional(&self.pool)
            .await?;
        row.as_ref().map(to_checkpoint).transpose()
    }

    async fn list(&self, thread_id: &str) -> Result<Vec<Checkpoint>> {
        let rows = sqlx::query(SELECT_ALL)
            .bind(thread_id)
            .fetch_all(&self.pool)
            .await?;
        rows.iter().map(to_checkpoint).collect()
    }

    async fn latest_of_all(&self) -> Result<Vec<Checkpoint>> {
        let rows = sqlx::query(SELECT_LATEST_OF_ALL).fetch_all(&self.pool).await?;
        rows.iter().map(to_checkpoint).collect()
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        sqlx::query("DELETE FROM checkpoints WHERE thread_id = $1")
            .bind(thread_id)
            .execute(&self.pool)
            .await?;
        Ok(())
    }
}