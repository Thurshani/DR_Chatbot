import { motion } from 'motion/react'
import type { Contribution, Counterfactual, RiskResult, SymptomAdjustment, Tier } from '../types'
import { RiskGauge } from './RiskGauge'

const TIER_COLOR: Record<Tier, string> = {
  low: 'var(--low)',
  moderate: 'var(--moderate)',
  high: 'var(--high)',
}
const TIER_BG: Record<Tier, string> = {
  low: 'var(--low-100)',
  moderate: 'var(--moderate-100)',
  high: 'var(--high-100)',
}
const TIER_WORD: Record<Tier, string> = { low: 'Low risk', moderate: 'Moderate risk', high: 'High risk' }

// Plain-English meaning of the tier — reassuring, never a diagnosis.
const TIER_TAKEAWAY: Record<Tier, string> = {
  low: 'This is a low estimate. Keep up your routine yearly eye checks.',
  moderate: "A moderate estimate — this isn't a diagnosis, but it's a good reason to book an eye check soon.",
  high: "A higher estimate. It doesn't mean you have retinopathy, but please see an eye specialist soon.",
}

const pct = (p: number) => `${Math.round(p * 100)}%`
// Whole numbers for BP/age/duration; one decimal for values like HbA1c (7.2%).
const fmtVal = (v: number) => (Number.isInteger(v) ? `${v}` : v.toFixed(1))

function ImpactCard({ c, index }: { c: Contribution; index: number }) {
  const provided = c.value !== null
  const raises = c.direction === 'increases'

  // Immutable factors (age, diabetes duration) are shown descriptively — no "raising your risk"
  // verdict, because the patient can't act on them and the model's coefficient sign for these can
  // be clinically counterintuitive (a young age must never be presented as "raising your risk").
  let tone: 'up' | 'down' | 'neutral'
  let verdict: string
  let arrow: string
  if (!provided) {
    tone = 'neutral'
    verdict = 'A typical value was used'
    arrow = '·'
  } else if (c.immutable) {
    tone = 'neutral'
    verdict = c.comparison ? `${c.comparison === 'higher' ? 'Higher' : 'Lower'} than typical` : 'About typical'
    arrow = '·'
  } else {
    tone = raises ? 'up' : 'down'
    const cmp = c.comparison ? ` (${c.comparison} than typical)` : ''
    verdict = raises ? `Raising your risk${cmp}` : `Working in your favour${cmp}`
    arrow = raises ? '↑' : '↓'
  }

  return (
    <motion.div
      className="impact"
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.35 + index * 0.1 }}
    >
      <div className="impact__head">
        <span className="impact__name">{c.label}</span>
        <span className="impact__value">
          {provided ? (
            <>
              {fmtVal(c.value as number)} <small>{c.unit}</small>
            </>
          ) : (
            'not provided'
          )}
        </span>
      </div>
      <div className="impact__track">
        {c.position !== null && (
          <motion.span
            className={`impact__dot impact__dot--${tone}`}
            initial={{ left: '50%', opacity: 0 }}
            animate={{ left: `${(c.position ?? 0.5) * 100}%`, opacity: 1 }}
            transition={{ duration: 0.7, delay: 0.45 + index * 0.1, ease: [0.22, 1, 0.36, 1] }}
          />
        )}
      </div>
      <div className={`impact__verdict impact__verdict--${tone}`}>
        <span className="impact__arrow">{arrow}</span>
        {verdict}
      </div>
    </motion.div>
  )
}

function SymptomRow({ s }: { s: SymptomAdjustment }) {
  const raises = s.probability_after >= s.probability_before
  return (
    <div className={`sym ${s.red_flag ? 'sym--flag' : ''}`}>
      <span className="sym__label">
        {s.red_flag && <span className="sym__badge">urgent</span>}
        You mentioned {s.label}
      </span>
      <span className={`sym__delta ${raises ? 'sym__delta--up' : 'sym__delta--down'}`}>
        {pct(s.probability_before)} <span className="sym__arrow">→</span> {pct(s.probability_after)}
      </span>
    </div>
  )
}

function CounterfactualCard({ cf, current }: { cf: Counterfactual; current: number }) {
  const clause = cf.changes
    .map((c) => `${c.label} from ${c.from_value} to ${c.to_value} mmHg`)
    .join(', and ')
  // Derive the verb from the actual change so the wording can never contradict the numbers
  // (the backend only ever emits reductions, but we don't hardcode "Lowering").
  const verb = cf.changes.every((c) => c.to_value <= c.from_value) ? 'Lowering' : 'Changing'
  return (
    <div className="cf__card">
      <p className="cf__lead">
        {verb} your <b>{clause}</b> would bring the estimate to:
      </p>
      <div className="cf__delta">
        <span className="cf__from">{pct(current)}</span>
        <span className="cf__arrow">→</span>
        <span className="cf__to">{pct(cf.new_probability)}</span>
      </div>
    </div>
  )
}

export function RiskResultCard({ result }: { result: RiskResult }) {
  const { tier, probability, contributions, counterfactuals } = result
  const symptoms = result.symptom_adjustments ?? []

  return (
    <motion.div
      className="result"
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="result__band" style={{ background: TIER_COLOR[tier] }} />
      <div className="result__body">
        {result.urgency !== 'none' && (
          <div className={`urgency urgency--${result.urgency}`}>
            <span className="urgency__tag">
              {result.urgency === 'emergency' ? 'Seek care now' : 'See a specialist within days'}
            </span>
            <p className="urgency__text">{result.urgency_reason}</p>
          </div>
        )}

        <div className="result__head">
          <div>
            <div className="result__pct">
              {Math.round(probability * 100)}
              <small>%</small>
            </div>
            <div className="result__label">estimated risk of retinopathy</div>
          </div>
          <span className="tier-badge" style={{ background: TIER_BG[tier], color: TIER_COLOR[tier] }}>
            {TIER_WORD[tier]}
          </span>
        </div>

        <RiskGauge probability={probability} />

        <p className="result__takeaway">{TIER_TAKEAWAY[tier]}</p>

        <div className="result__action">
          <div>
            <strong>What to do next</strong>
            {result.action}
          </div>
        </div>

        <div className="block">
          <h3 className="block__title">What's affecting your estimate</h3>
          <p className="block__note">Your details, and how each one moves this number.</p>
          <div className="impacts">
            {contributions.map((c, i) => (
              <ImpactCard c={c} index={i} key={c.feature} />
            ))}
          </div>
        </div>

        {symptoms.length > 0 && (
          <div className="block">
            <h3 className="block__title">Symptoms you reported</h3>
            <p className="block__note">
              Based on published evidence, each reported symptom nudges the estimate. This is a guide,
              not a diagnosis — only an eye exam can confirm anything.
            </p>
            <div className="syms">
              {symptoms.map((s) => (
                <SymptomRow s={s} key={s.category} />
              ))}
            </div>
          </div>
        )}

        {counterfactuals.length > 0 && (
          <div className="block">
            <h3 className="block__title">What could lower it</h3>
            <p className="block__note">
              Blood pressure is the one factor here you can change — age and diabetes duration can't.
              These are what-if estimates from the model, not medical advice.
            </p>
            <div className="cf">
              {counterfactuals.map((cf, i) => (
                <CounterfactualCard cf={cf} current={probability} key={i} />
              ))}
            </div>
          </div>
        )}
      </div>
    </motion.div>
  )
}
