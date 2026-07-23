// Mirrors the backend Pydantic schemas (see backend/app/schemas.py).

export type Tier = 'low' | 'moderate' | 'high'
export type Urgency = 'none' | 'days' | 'emergency'
export type State = 'collecting' | 'result' | 'faq'

export interface Contribution {
  feature: string
  label: string
  direction: 'increases' | 'decreases'
  magnitude: number
  value: number | null
  unit: string
  position: number | null
  comparison: 'higher' | 'lower' | null
  immutable: boolean
}

export interface CounterfactualChange {
  feature: string
  label: string
  from_value: number
  to_value: number
}

export interface Counterfactual {
  changes: CounterfactualChange[]
  new_probability: number
  method: 'dice' | 'deterministic'
}

export interface SymptomAdjustment {
  category: string
  label: string
  likelihood_ratio: number
  probability_before: number
  probability_after: number
  red_flag: boolean
}

export interface RiskResult {
  probability: number
  prior_probability: number
  tier: Tier
  action: string
  urgency: Urgency
  urgency_reason: string | null
  symptom_adjustments: SymptomAdjustment[]
  contributions: Contribution[]
  counterfactuals: Counterfactual[]
  collected_features: Record<string, number | null>
  imputed_features: string[]
  disclaimer: string
}

export interface ChatResponse {
  session_id: string
  state: State
  messages: string[]
  awaiting: string | null
  result: RiskResult | null
  collected: number
  total: number
}

export interface SessionStartResponse {
  session_id: string
  state: State
  messages: string[]
  awaiting: string | null
  collected: number
  total: number
}

// UI-side chat item model.
export type ChatItem =
  | { kind: 'bot'; id: string; text: string }
  | { kind: 'user'; id: string; text: string }
  | { kind: 'result'; id: string; result: RiskResult }
