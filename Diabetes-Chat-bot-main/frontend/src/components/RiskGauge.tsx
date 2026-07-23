import { motion } from 'motion/react'

/** Horizontal clinical risk meter with Low/Moderate/High zones and an animated marker. */
export function RiskGauge({ probability }: { probability: number }) {
  const pct = Math.max(0, Math.min(1, probability)) * 100
  return (
    <div className="gauge">
      <div className="gauge__track">
        <motion.div
          className="gauge__marker"
          initial={{ left: '0%', opacity: 0 }}
          animate={{ left: `${pct}%`, opacity: 1 }}
          transition={{ duration: 1.1, delay: 0.35, ease: [0.22, 1, 0.36, 1] }}
        />
      </div>
      <div className="gauge__scale">
        <span>Low · 0%</span>
        <span>Moderate · 30%</span>
        <span>High · 60–100%</span>
      </div>
    </div>
  )
}
