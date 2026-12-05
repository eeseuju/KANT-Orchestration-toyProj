use crate::engine::Result;
use serde::{Deserialize, Serialize};
use sqlx::Row;
use sqlx::postgres::{PgPool, PgPoolOptions, PgRow};
use std::future::Future;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Contact {
    pub id: i32,
    pub name: String,
    pub email: String,
}

// 주소록 저장소
pub trait ContactStore: Send + Sync {
    // 이름이 정확히 같은 연락처를 모두 찾는다.
    fn find_by_name(&self, name: &str) -> impl Future<Output = Result<Vec<Contact>>> + Send;
    fn add(&self, name: &str, email: &str) -> impl Future<Output = Result<Contact>> + Send;
}

// 테스트용: 메모리에만 저장
#[derive(Clone, Default)]
pub struct MemoryContacts {
    rows: Arc<Mutex<Vec<Contact>>>,
}

impl MemoryContacts {
    pub fn new() -> Self {
        Self::default()
    }
}

impl ContactStore for MemoryContacts {
    async fn find_by_name(&self, name: &str) -> Result<Vec<Contact>> {
        let rows = self.rows.lock().unwrap();
        Ok(rows.iter().filter(|c| c.name == name).cloned().collect())
    }

    async fn add(&self, name: &str, email: &str) -> Result<Contact> {
        let mut rows = self.rows.lock().unwrap();
        let c = Contact {
            id: rows.len() as i32 + 1,
            name: name.into(),
            email: email.into(),
        };
        rows.push(c.clone());
        Ok(c)
    }
}

const SELECT_BY_NAME: &str = "SELECT id, name, email FROM contacts WHERE name = $1 ORDER BY id";
const INSERT: &str = "INSERT INTO contacts (name, email) VALUES ($1, $2) RETURNING id, name, email";

// PostgreSQL 저장: PostgresSaver와 연결 풀을 따로 만들고 합친다.
#[derive(Clone)]
pub struct PgContacts {
    pool: PgPool,
}

impl PgContacts {
    pub async fn connect(database_url: &str) -> Result<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(5)
            .connect(database_url)
            .await?;
        Self::with_pool(pool).await
    }
    
    pub async fn with_pool(pool: PgPool) -> Result<Self> {
        sqlx::raw_sql(include_str!("../../migrations/002_contacts.sql"))
            .execute(&pool)
            .await?;
        Ok(Self { pool })
    }
}

fn to_contact(row: &PgRow) -> Result<Contact> {
    Ok(Contact {
        id: row.try_get("id")?,
        name: row.try_get("name")?,
        email: row.try_get("email")?,
    })
}

impl ContactStore for PgContacts {
    async fn find_by_name(&self, name: &str) -> Result<Vec<Contact>> {
        let rows = sqlx::query(SELECT_BY_NAME)
            .bind(name)
            .fetch_all(&self.pool)
            .await?;
        rows.iter().map(to_contact).collect()
    }

    async fn add(&self, name: &str, email: &str) -> Result<Contact> {
        let row = sqlx::query(INSERT)
            .bind(name)
            .bind(email)
            .fetch_one(&self.pool)
            .await?;
        to_contact(&row)
    }
}
