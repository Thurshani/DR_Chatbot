import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import type { ChatItem, ChatResponse, SessionStartResponse } from '../types'

// Ordered feature names, used to render the 4-step progress rail.
export const FEATURE_STEPS = ['age', 'diabetes_duration', 'systolic_bp', 'diastolic_bp'] as const

let counter = 0
const nextId = () => `${Date.now()}-${counter++}`

export function useChat() {
  const [items, setItems] = useState<ChatItem[]>([])
  const [awaiting, setAwaiting] = useState<string | null>(null)
  const [collected, setCollected] = useState(0)
  const [total, setTotal] = useState<number>(FEATURE_STEPS.length)
  const [busy, setBusy] = useState(false)
  const [finished, setFinished] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const sessionId = useRef<string | null>(null)
  const started = useRef(false)

  const absorb = useCallback((res: ChatResponse | SessionStartResponse) => {
    const additions: ChatItem[] = res.messages.map((text) => ({ kind: 'bot', id: nextId(), text }))
    if ('result' in res && res.result) {
      additions.push({ kind: 'result', id: nextId(), result: res.result })
    }
    setItems((prev) => [...prev, ...additions])
    setAwaiting(res.awaiting)
    setCollected(res.collected)
    if (res.total) setTotal(res.total)
    if (res.state === 'faq' || res.state === 'result') setFinished(true)
  }, [])

  useEffect(() => {
    if (started.current) return
    started.current = true
    setBusy(true)
    api
      .startSession()
      .then((res) => {
        sessionId.current = res.session_id
        absorb(res)
      })
      .catch((e: Error) => setError(e.message))
      .finally(() => setBusy(false))
  }, [absorb])

  const send = useCallback(
    async (text: string) => {
      const trimmed = text.trim()
      if (!trimmed || !sessionId.current || busy) return
      setError(null)
      setItems((prev) => [...prev, { kind: 'user', id: nextId(), text: trimmed }])
      setBusy(true)
      try {
        const res = await api.sendMessage(sessionId.current, trimmed)
        absorb(res)
      } catch (e) {
        // Stale session (e.g. the backend restarted in dev) — start a fresh one and resend.
        if ((e as { status?: number }).status === 404) {
          try {
            const fresh = await api.startSession()
            sessionId.current = fresh.session_id
            setItems((prev) => [
              ...prev,
              { kind: 'bot', id: nextId(), text: 'The server restarted, so I started a fresh session — let’s continue.' },
            ])
            const res = await api.sendMessage(fresh.session_id, trimmed)
            absorb(res)
          } catch (retryErr) {
            setError((retryErr as Error).message)
          }
        } else {
          setError((e as Error).message)
        }
      } finally {
        setBusy(false)
      }
    },
    [absorb, busy],
  )

  return { items, awaiting, collected, total, busy, finished, error, send }
}
