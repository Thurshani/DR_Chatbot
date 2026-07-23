import { FormEvent, useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { useChat } from './hooks/useChat'
import { RiskResultCard } from './components/RiskResultCard'
import { SendIcon, ShieldIcon } from './components/icons'

function ProgressRail({ collected, total, finished }: { collected: number; total: number; finished: boolean }) {
  const label = finished ? 'Assessment complete' : `${collected} of ${total} details gathered`
  return (
    <div className="progress">
      <span>{label}</span>
      <div className="progress__dots">
        {Array.from({ length: total }).map((_, i) => {
          const state = finished || i < collected ? 'done' : i === collected ? 'active' : ''
          return <span key={i} className={`progress__dot ${state ? `progress__dot--${state}` : ''}`} />
        })}
      </div>
    </div>
  )
}

function TypingIndicator() {
  return (
    <div className="row row--bot">
      <div className="bubble bubble--bot">
        <div className="typing">
          <span />
          <span />
          <span />
        </div>
      </div>
    </div>
  )
}

export default function App() {
  const { items, collected, total, busy, finished, error, send } = useChat()
  const [draft, setDraft] = useState('')
  const streamEnd = useRef<HTMLDivElement>(null)

  useEffect(() => {
    streamEnd.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [items, busy])

  const onSubmit = (e: FormEvent) => {
    e.preventDefault()
    send(draft)
    setDraft('')
  }

  return (
    <div className="app">
      <div className="shell">
        <header className="masthead">
          <span className="masthead__eyebrow">
            <span className="masthead__pulse" /> Retinal risk · triage assistant
          </span>
          <h1 className="masthead__title">
            Know your <em>retinopathy</em> risk.
          </h1>
          <p className="masthead__sub">
            A short, private conversation estimates your risk of diabetic retinopathy from a few
            clinical details — and shows what most influences it.
          </p>
        </header>

        <ProgressRail collected={collected} total={total} finished={finished} />

        <main className="stream">
          <AnimatePresence initial={false}>
            {items.map((item) => {
              if (item.kind === 'result') {
                return (
                  <motion.div key={item.id} layout>
                    <RiskResultCard result={item.result} />
                  </motion.div>
                )
              }
              const isUser = item.kind === 'user'
              return (
                <motion.div
                  key={item.id}
                  className={`row row--${isUser ? 'user' : 'bot'}`}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.35, ease: 'easeOut' }}
                >
                  <div className={`bubble bubble--${isUser ? 'user' : 'bot'}`}>{item.text}</div>
                </motion.div>
              )
            })}
          </AnimatePresence>
          {busy && <TypingIndicator />}
          {error && (
            <div className="row row--bot">
              <div className="bubble bubble--bot" style={{ color: 'var(--high)' }}>
                Something went wrong: {error}. Is the backend running on port 8010?
              </div>
            </div>
          )}
          <div ref={streamEnd} />
        </main>

        <form className="composer" onSubmit={onSubmit}>
          <div className="composer__inner">
            <input
              className="composer__input"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              placeholder={finished ? 'Ask a question about your result…' : 'Type your answer…'}
              disabled={busy && items.length === 0}
              aria-label="Your message"
            />
            <button className="composer__send" type="submit" disabled={busy || !draft.trim()} aria-label="Send">
              <SendIcon />
            </button>
          </div>
          <div className="disclaimer">
            <ShieldIcon />
            <span>
              Not a medical device. This is a research prototype that estimates risk for triage — it
              does not diagnose diabetic retinopathy or replace an eye examination.
            </span>
          </div>
        </form>
      </div>
    </div>
  )
}
