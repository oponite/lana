//! Outcome identity for finite values that share a dependency.
//!
//! Values with one `dependency_id` describe the same source, so they combine
//! outcome by outcome. Inside a branch, or inside one path alternative, only
//! the outcomes that lead there exist. A path set never holds another value of
//! its own dependency: `linked_paths` splits such results by outcome.

use super::*;

/// The deepest nested value `limit_outcomes` rebuilds, as in `lift_pointwise`.
const OUTCOME_DEPTH_LIMIT: usize = 64;

fn dependency_of(value: &Value) -> Option<u64> {
    match &value.kind {
        ValueKind::Possibility(law) => Some(law.dependency_id),
        ValueKind::PathSet(paths) => Some(paths.dependency_id),
        _ => None,
    }
}

fn may_hold_outcomes(value: &Value) -> bool {
    value.reactive.is_some()
        || matches!(
            value.kind,
            ValueKind::Possibility(_)
                | ValueKind::PathSet(_)
                | ValueKind::Array(_)
                | ValueKind::Map(_)
                | ValueKind::Adt(_)
                | ValueKind::ObjectValue(_)
        )
}

fn total_weight(outcomes: &[(u32, f64)]) -> f64 {
    outcomes.iter().map(|(_, weight)| weight).sum()
}

fn outcome_ids(outcomes: &[(u32, f64)]) -> Vec<u32> {
    outcomes.iter().map(|(outcome, _)| *outcome).collect()
}

/// A finite value as groups of outcomes that share one result.
struct OutcomeGroups {
    weighted: bool,
    groups: Vec<(bool, Vec<(u32, f64)>, Value)>,
}

/// Bytecode before v5 weights an unweighted set uniformly, as its guards do.
fn outcome_groups(value: &Value, legacy_weights: bool) -> Option<OutcomeGroups> {
    match &value.kind {
        ValueKind::Possibility(law) => Some(OutcomeGroups {
            weighted: law.weights.is_some() || legacy_weights,
            groups: law
                .values
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    let weight = match &law.weights {
                        Some(weights) => weights[index],
                        None if legacy_weights => 1.0 / law.values.len() as f64,
                        None => 0.0,
                    };
                    (true, vec![(law.outcome(index), weight)], value.clone())
                })
                .collect(),
        }),
        ValueKind::PathSet(paths) => Some(OutcomeGroups {
            weighted: paths.alternatives.iter().all(|a| a.weight.is_some()),
            groups: paths
                .alternatives
                .iter()
                .map(|a| (a.guard, a.outcomes.clone(), a.result.clone()))
                .collect(),
        }),
        _ => None,
    }
}

impl<'a> Vm<'a> {
    /// Whether a value depends on `dependency`, looking through nested paths
    /// and immutable or plain containers. Iterative: path sets can nest deeply.
    fn mentions(&self, value: &Value, dependency: u64) -> bool {
        if !may_hold_outcomes(value) {
            return false;
        }
        let mut seen = HashSet::new();
        let mut stack = vec![value.clone()];
        while let Some(value) = stack.pop() {
            let value = self.reactive_value(&value);
            if dependency_of(&value) == Some(dependency) {
                return true;
            }
            let mut push = |children: &mut dyn Iterator<Item = &Value>| {
                stack.extend(children.filter(|child| may_hold_outcomes(child)).cloned());
            };
            match &value.kind {
                ValueKind::PathSet(v) if seen.insert(Arc::as_ptr(v) as usize) => {
                    push(&mut v.alternatives.iter().map(|a| &a.result))
                }
                ValueKind::Array(v) if seen.insert(Arc::as_ptr(v) as usize) => {
                    push(&mut v.lock().unwrap().items.iter())
                }
                ValueKind::Map(v) if seen.insert(Arc::as_ptr(v) as usize) => {
                    push(&mut v.lock().unwrap().entries.iter().map(|e| &e.value))
                }
                ValueKind::Adt(v) if seen.insert(Arc::as_ptr(v) as usize) => {
                    push(&mut v.fields.iter())
                }
                ValueKind::ObjectValue(v) if seen.insert(Arc::as_ptr(v) as usize) => {
                    push(&mut v.fields.iter())
                }
                _ => {}
            }
        }
        false
    }

    /// Keep only `outcomes` of `dependency` in a value. The value must cover
    /// every one of them; a single remaining outcome yields its plain result.
    pub(super) fn limit_outcomes(
        &mut self,
        source: &Value,
        dependency: u64,
        outcomes: &[u32],
        depth: usize,
    ) -> Result<Value, LanaError> {
        if !self.mentions(source, dependency) {
            return Ok(source.clone());
        }
        if depth >= OUTCOME_DEPTH_LIMIT {
            return Err(LanaError::Limit);
        }
        let current = self.reactive_value(source);
        let mut limited = match &current.kind {
            ValueKind::Possibility(law) => {
                self.charge_bounded_work(outcomes.len() as u64)?;
                let positions = outcomes
                    .iter()
                    .map(|&outcome| law.position(outcome))
                    .collect::<Option<Vec<usize>>>()
                    .ok_or(LanaError::UnsupportedOperation)?;
                if let [position] = positions[..] {
                    law.values[position].clone()
                } else if positions.len() == law.values.len() {
                    current.clone()
                } else {
                    let weights = law.weights.as_ref().map(|weights| {
                        let total: f64 = positions.iter().map(|&i| weights[i]).sum();
                        positions.iter().map(|&i| weights[i] / total).collect()
                    });
                    Value::possibility(self.managed_payload(Possibility {
                        values: positions.iter().map(|&i| law.values[i].clone()).collect(),
                        weights,
                        dependency_id: dependency,
                        outcomes: Some(outcomes.to_vec()),
                    })?)
                }
            }
            ValueKind::PathSet(paths) if paths.dependency_id == dependency => {
                self.charge_bounded_work(outcomes.len() as u64)?;
                let mut alternatives = Vec::new();
                let mut covered = 0;
                for alternative in &paths.alternatives {
                    let kept: Vec<(u32, f64)> = alternative
                        .outcomes
                        .iter()
                        .filter(|(outcome, _)| outcomes.binary_search(outcome).is_ok())
                        .copied()
                        .collect();
                    covered += kept.len();
                    if !kept.is_empty() {
                        alternatives.push(PathAlternative {
                            outcomes: kept,
                            ..alternative.clone()
                        });
                    }
                }
                if covered != outcomes.len() {
                    return Err(LanaError::UnsupportedOperation);
                }
                if alternatives.len() == 1 {
                    alternatives.remove(0).result
                } else {
                    let total: f64 = alternatives.iter().map(|a| total_weight(&a.outcomes)).sum();
                    for alternative in &mut alternatives {
                        alternative.weight = alternative
                            .weight
                            .map(|_| total_weight(&alternative.outcomes) / total);
                    }
                    Value::paths(self.managed_payload(PathSet {
                        alternatives,
                        dependency_id: dependency,
                    })?)
                }
            }
            ValueKind::PathSet(paths) => {
                let mut alternatives = Vec::with_capacity(paths.alternatives.len());
                for alternative in &paths.alternatives {
                    alternatives.push(PathAlternative {
                        result: self.limit_outcomes(
                            &alternative.result,
                            dependency,
                            outcomes,
                            depth + 1,
                        )?,
                        ..alternative.clone()
                    });
                }
                Value::paths(self.managed_payload(PathSet {
                    alternatives,
                    dependency_id: paths.dependency_id,
                })?)
            }
            // Results behind a path cannot be written through, so a copy is safe.
            ValueKind::Array(array) => {
                let (items, frozen) = {
                    let array = array.lock().unwrap();
                    (array.items.to_vec(), array.frozen)
                };
                let items = self.limit_all(&items, dependency, outcomes, depth)?;
                let mut copy = Array::from_items(&self.heap, items)?;
                copy.frozen = frozen;
                Value::array(Arc::new(Mutex::new(copy)))
            }
            ValueKind::Map(map) => {
                let (entries, frozen) = {
                    let map = map.lock().unwrap();
                    (map.entries.to_vec(), map.frozen)
                };
                let mut copy = Map::new(&self.heap, entries.len())?;
                for entry in entries {
                    let value =
                        self.limit_outcomes(&entry.value, dependency, outcomes, depth + 1)?;
                    copy.push_unique(entry.key, value)?;
                }
                copy.frozen = frozen;
                Value::map(Arc::new(Mutex::new(copy)))
            }
            ValueKind::Adt(adt) => {
                let fields = self.limit_all(&adt.fields, dependency, outcomes, depth)?;
                Value::adt(self.managed_payload(Adt {
                    variant: adt.variant,
                    fields,
                })?)
            }
            ValueKind::ObjectValue(object) => {
                let fields = self.limit_all(&object.fields, dependency, outcomes, depth)?;
                let mut value = Value::null();
                value.kind = ValueKind::ObjectValue(self.managed_payload(ObjectValue {
                    descriptor: object.descriptor.clone(),
                    fields,
                })?);
                value
            }
            _ => return Err(LanaError::UnsupportedOperation),
        };
        if limited.derivation.is_none() {
            limited.derivation = source.derivation.clone();
        }
        Ok(limited)
    }

    fn limit_all(
        &mut self,
        values: &[Value],
        dependency: u64,
        outcomes: &[u32],
        depth: usize,
    ) -> Result<Vec<Value>, LanaError> {
        values
            .iter()
            .map(|value| self.limit_outcomes(value, dependency, outcomes, depth + 1))
            .collect()
    }

    /// Limit an operand to the outcomes of the branches being executed.
    /// `None` means no active branch affects it.
    pub(super) fn limit_to_branch(&mut self, value: &Value) -> Result<Option<Value>, LanaError> {
        if self.active_outcomes.is_empty() || !may_hold_outcomes(value) {
            return Ok(None);
        }
        let mut limited = None;
        // An inner branch on the same dependency already holds a subset.
        for index in (0..self.active_outcomes.len()).rev() {
            let (dependency, outcomes) = self.active_outcomes[index].clone();
            if self.active_outcomes[index + 1..]
                .iter()
                .any(|(inner, _)| *inner == dependency)
            {
                continue;
            }
            let current = limited.as_ref().unwrap_or(value);
            if self.mentions(current, dependency) {
                limited = Some(self.limit_outcomes(current, dependency, &outcomes, 0)?);
            }
        }
        Ok(limited)
    }

    /// Build a path set, splitting any result that still depends on the same
    /// source so that every alternative holds only outcomes that lead to it.
    pub(super) fn linked_paths(
        &mut self,
        alternatives: Vec<PathAlternative>,
        dependency: u64,
    ) -> Result<Value, LanaError> {
        let mut linked = Vec::with_capacity(alternatives.len());
        for alternative in alternatives {
            if !self.mentions(&alternative.result, dependency) {
                linked.push(alternative);
                continue;
            }
            let current = self.reactive_value(&alternative.result);
            let groups: Vec<Vec<(u32, f64)>> = match &current.kind {
                ValueKind::PathSet(inner) if inner.dependency_id == dependency => inner
                    .alternatives
                    .iter()
                    .map(|inner| {
                        let inner: HashSet<u32> = inner.outcomes.iter().map(|(o, _)| *o).collect();
                        alternative
                            .outcomes
                            .iter()
                            .filter(|(outcome, _)| inner.contains(outcome))
                            .copied()
                            .collect::<Vec<_>>()
                    })
                    .filter(|group| !group.is_empty())
                    .collect(),
                _ => alternative.outcomes.iter().map(|o| vec![*o]).collect(),
            };
            if groups.iter().map(Vec::len).sum::<usize>() != alternative.outcomes.len() {
                return Err(LanaError::UnsupportedOperation);
            }
            for outcomes in groups {
                linked.push(PathAlternative {
                    guard: alternative.guard,
                    weight: alternative.weight.map(|_| total_weight(&outcomes)),
                    result: self.limit_outcomes(
                        &alternative.result,
                        dependency,
                        &outcome_ids(&outcomes),
                        0,
                    )?,
                    outcomes,
                });
            }
        }
        Ok(Value::paths(self.managed_payload(PathSet {
            alternatives: linked,
            dependency_id: dependency,
        })?))
    }

    /// Lift a binary operation when at least one operand is a path set.
    pub(super) fn lift_paths(
        &mut self,
        left: &Value,
        right: &Value,
        kind: PureKind,
        operation: u32,
    ) -> Result<Value, LanaError> {
        let (left_dependency, right_dependency) = (dependency_of(left), dependency_of(right));
        if left_dependency == right_dependency {
            return self.lift_same_source(left, right, kind, operation);
        }
        // Different sources combine only where one operand already contains the
        // other's source; anything else would assume independence.
        let (paths, other, paths_left) = match (&left.kind, &right.kind) {
            (ValueKind::PathSet(paths), _)
                if right_dependency.is_none_or(|id| self.mentions(left, id)) =>
            {
                (paths.clone(), right, true)
            }
            (_, ValueKind::PathSet(paths))
                if left_dependency.is_none_or(|id| self.mentions(right, id)) =>
            {
                (paths.clone(), left, false)
            }
            _ => return Err(LanaError::UnsupportedOperation),
        };
        let dependency = paths.dependency_id;
        let mut alternatives = Vec::with_capacity(paths.alternatives.len());
        for alternative in &paths.alternatives {
            let other =
                self.limit_outcomes(other, dependency, &outcome_ids(&alternative.outcomes), 0)?;
            let (left, right) = if paths_left {
                (&alternative.result, &other)
            } else {
                (&other, &alternative.result)
            };
            let mut result = Value::null();
            let error = self.lift_binary_raw(left, right, kind, operation, &mut result);
            if error != LanaError::Ok {
                return Err(error);
            }
            alternatives.push(PathAlternative {
                result,
                ..alternative.clone()
            });
        }
        if may_hold_outcomes(other) {
            return self.linked_paths(alternatives, dependency);
        }
        // A plain operand cannot introduce the source again; skip the scan.
        Ok(Value::paths(self.managed_payload(PathSet {
            alternatives,
            dependency_id: dependency,
        })?))
    }

    /// Combine two values of one source outcome by outcome.
    fn lift_same_source(
        &mut self,
        left: &Value,
        right: &Value,
        kind: PureKind,
        operation: u32,
    ) -> Result<Value, LanaError> {
        let legacy_weights = self.chunk.version < lana_bytecode::opcode::LABC_VERSION_5;
        let (Some(dependency), Some(a), Some(b)) = (
            dependency_of(left),
            outcome_groups(left, legacy_weights),
            outcome_groups(right, legacy_weights),
        ) else {
            return Err(LanaError::UnsupportedOperation);
        };
        let left_is_paths = matches!(left.kind, ValueKind::PathSet(_));
        let mut lookup = HashMap::new();
        for (index, (_, outcomes, _)) in b.groups.iter().enumerate() {
            for &(outcome, weight) in outcomes {
                lookup.insert(outcome, (index, weight));
            }
        }
        let count: usize = a.groups.iter().map(|(_, outcomes, _)| outcomes.len()).sum();
        self.charge_bounded_work(count as u64)?;
        if a.weighted != b.weighted || count != lookup.len() {
            return Err(LanaError::UnsupportedOperation);
        }
        let a_total: f64 = a.groups.iter().map(|(_, o, _)| total_weight(o)).sum();
        let b_total: f64 = b.groups.iter().map(|(_, o, _)| total_weight(o)).sum();
        let mut alternatives = Vec::new();
        for (guard, outcomes, left_value) in &a.groups {
            let mut parts: BTreeMap<usize, Vec<(u32, f64)>> = BTreeMap::new();
            for &(outcome, weight) in outcomes {
                let &(index, other) = lookup
                    .get(&outcome)
                    .ok_or(LanaError::UnsupportedOperation)?;
                // Reassigned weights describe a different law of the same source.
                if a.weighted && (weight / a_total - other / b_total).abs() > 1e-12 {
                    return Err(LanaError::UnsupportedOperation);
                }
                parts.entry(index).or_default().push((outcome, weight));
            }
            for (index, outcomes) in parts {
                let (right_guard, _, right_value) = &b.groups[index];
                let mut result = Value::null();
                let error =
                    self.lift_binary_raw(left_value, right_value, kind, operation, &mut result);
                if error != LanaError::Ok {
                    return Err(error);
                }
                alternatives.push(PathAlternative {
                    guard: if left_is_paths { *guard } else { *right_guard },
                    weight: a.weighted.then(|| total_weight(&outcomes) / a_total),
                    result,
                    outcomes,
                });
            }
        }
        Ok(Value::paths(self.managed_payload(PathSet {
            alternatives,
            dependency_id: dependency,
        })?))
    }
}
