//! Append-only event ledger, mirroring `6aacbde2f67f:runtime/c/ledger.c` and
//! `6aacbde2f67f:runtime/include/ledger.h`.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::Arc;

use lana_bytecode::LanaError;
use lana_vm::value::{Map, Value, ValueKind};

use crate::data::json_parse;
use crate::store::{
    store_commit, store_current_revision, store_get, store_get_path, store_put, Store,
};

/// Input to `ledger_append`, mirroring `LanaEventInput`.
pub struct EventInput {
    pub schema_version: u32,
    pub entity: Arc<str>,
    pub actor: Arc<str>,
    pub action: Arc<str>,
    pub reason: Option<Arc<str>>,
    pub timestamp: u64,
    pub correction_of: u64,
}

/// A stored event, mirroring `LanaEvent`.
pub struct Event {
    pub schema_version: u32,
    pub event_id: u64,
    pub entity: Arc<str>,
    pub actor: Arc<str>,
    pub action: Arc<str>,
    pub reason: Arc<str>,
    pub timestamp: u64,
    pub revision: u64,
    pub correction_of: u64,
}

/// A query filter, mirroring `LanaLedgerQuery`.
pub struct LedgerQuery {
    pub schema_version: u32,
    pub entity: Option<Arc<str>>,
    pub actor: Option<Arc<str>>,
    pub action: Option<Arc<str>>,
    pub start_timestamp: u64,
    pub end_timestamp: u64,
}

/// The ledger, mirroring `struct LanaLedger`. Borrows the store it appends to.
pub struct Ledger<'a> {
    store: &'a mut Store,
    journal: Option<File>,
}

fn text_ok(text: &str) -> bool {
    !text.is_empty()
}

fn map_text(map: &Map, key: &str) -> Result<Arc<str>, LanaError> {
    match map.get(key) {
        Some(Value {
            kind: ValueKind::String(s),
            ..
        }) => Ok(s.clone()),
        _ => Err(LanaError::Corruption),
    }
}

fn map_number(map: &Map, key: &str) -> Result<u64, LanaError> {
    match map.get(key) {
        Some(Value {
            kind: ValueKind::Number(n),
            ..
        }) if n.is_finite() && *n >= 0.0 && *n < 18446744073709551616.0 && n.fract() == 0.0 => {
            Ok(*n as u64)
        }
        Some(Value {
            kind: ValueKind::String(s),
            ..
        }) if !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()) => {
            s.parse().map_err(|_| LanaError::Corruption)
        }
        _ => Err(LanaError::Corruption),
    }
}

pub fn ledger_open(store: &mut Store) -> Result<Ledger<'_>, LanaError> {
    let path = store_get_path(store)?;
    let journal_path = format!("{}/ledger.journal", path);
    let journal = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(&journal_path)
        .map_err(|_| LanaError::Io)?;
    Ok(Ledger {
        store,
        journal: Some(journal),
    })
}

pub fn ledger_append(ledger: &mut Ledger<'_>, input: &EventInput) -> Result<Event, LanaError> {
    if input.schema_version != 1
        || !text_ok(&input.entity)
        || !text_ok(&input.actor)
        || !text_ok(&input.action)
    {
        return Err(LanaError::Schema);
    }
    let journal = ledger.journal.as_mut().ok_or(LanaError::InvalidState)?;
    let revision = store_current_revision(ledger.store)?;
    if revision.revision_id == u64::MAX {
        return Err(LanaError::Io);
    }
    let key = format!("event/{}", revision.revision_id + 1);
    let json = format!(
        "{{\"action\":{},\"actor\":{},\"correction_of\":{},\"entity\":{},\"reason\":{},\"timestamp\":{}}}",
        crate::codec::encode_value(&Value::string(input.action.clone()))?,
        crate::codec::encode_value(&Value::string(input.actor.clone()))?,
        input.correction_of,
        crate::codec::encode_value(&Value::string(input.entity.clone()))?,
        crate::codec::encode_value(&Value::string(input.reason.clone().unwrap_or_else(|| Arc::from(""))))?,
        input.timestamp
    );
    writeln!(journal, "{}", json).map_err(|_| LanaError::Io)?;
    journal.flush().map_err(|_| LanaError::Io)?;
    store_put(ledger.store, &key, &Value::string(Arc::from(json.as_str())))?;
    let committed = store_commit(ledger.store)?;
    Ok(Event {
        schema_version: 1,
        event_id: committed.revision_id,
        entity: input.entity.clone(),
        actor: input.actor.clone(),
        action: input.action.clone(),
        reason: input.reason.clone().unwrap_or_else(|| Arc::from("")),
        timestamp: input.timestamp,
        revision: committed.revision_id,
        correction_of: input.correction_of,
    })
}

fn scan_events(
    store: &Store,
    entity: Option<&str>,
    actor: Option<&str>,
    action: Option<&str>,
    start_timestamp: u64,
    end_timestamp: u64,
) -> Result<Vec<Event>, LanaError> {
    let revision = store_current_revision(store)?;
    let mut events = Vec::new();
    for index in 1..=revision.revision_id {
        let key = format!("event/{}", index);
        let raw = match store_get(store, &key) {
            Ok(raw) => raw,
            Err(LanaError::NotFound) => continue,
            Err(e) => return Err(e),
        };
        let map = match &raw.kind {
            ValueKind::String(s) => {
                let parsed = json_parse(s)?;
                match parsed.kind {
                    ValueKind::Map(map) => map,
                    _ => return Err(LanaError::Corruption),
                }
            }
            _ => return Err(LanaError::Corruption),
        };
        let map = map.lock().unwrap();
        let event_entity = map_text(&map, "entity")?;
        let event_actor = map_text(&map, "actor")?;
        let event_action = map_text(&map, "action")?;
        let event_reason = map_text(&map, "reason")?;
        let timestamp = map_number(&map, "timestamp")?;
        if entity.is_some_and(|e| e != &*event_entity) {
            continue;
        }
        if actor.is_some_and(|a| a != &*event_actor) {
            continue;
        }
        if action.is_some_and(|a| a != &*event_action) {
            continue;
        }
        if start_timestamp != 0 && timestamp < start_timestamp {
            continue;
        }
        if end_timestamp != 0 && timestamp > end_timestamp {
            continue;
        }
        events.push(Event {
            schema_version: 1,
            event_id: index,
            entity: event_entity,
            actor: event_actor,
            action: event_action,
            reason: event_reason,
            timestamp,
            revision: index,
            correction_of: map_number(&map, "correction_of")?,
        });
    }
    Ok(events)
}

pub fn ledger_query(ledger: &Ledger<'_>, query: &LedgerQuery) -> Result<Vec<Event>, LanaError> {
    if query.schema_version != 1
        || (query.start_timestamp > query.end_timestamp && query.end_timestamp != 0)
    {
        return Err(LanaError::InvalidState);
    }
    let events = scan_events(
        ledger.store,
        query.entity.as_deref(),
        query.actor.as_deref(),
        query.action.as_deref(),
        query.start_timestamp,
        query.end_timestamp,
    )?;
    if events.is_empty() {
        return Err(LanaError::NoMatchingEvent);
    }
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("lana_ledger_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.to_str().unwrap().to_string()
    }

    #[test]
    fn append_and_query() {
        let path = temp_store("append");
        let mut store = crate::store::store_open(&crate::store::StoreOptions {
            schema_version: 1,
            path: path.clone(),
            timeout_ms: 0,
        })
        .unwrap();
        let mut ledger = ledger_open(&mut store).unwrap();
        let event = ledger_append(
            &mut ledger,
            &EventInput {
                schema_version: 1,
                entity: Arc::from("e\"1\\\n"),
                actor: Arc::from("a1"),
                action: Arc::from("grant"),
                reason: None,
                timestamp: u64::MAX,
                correction_of: u64::MAX - 1,
            },
        )
        .unwrap();
        assert_eq!(event.event_id, 1);
        let events = ledger_query(
            &ledger,
            &LedgerQuery {
                schema_version: 1,
                entity: Some(Arc::from("e\"1\\\n")),
                actor: None,
                action: None,
                start_timestamp: 0,
                end_timestamp: 0,
            },
        )
        .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].action, Arc::from("grant"));
        assert_eq!(&*events[0].reason, "");
        assert_eq!(events[0].timestamp, u64::MAX);
        assert_eq!(events[0].correction_of, u64::MAX - 1);
        let _ = std::fs::remove_dir_all(&path);
    }
}
