import type { ChatResponse, SessionStartResponse } from '../types'

// Relative by default (Vite dev proxy forwards /api to the backend). Override with VITE_API_BASE.
const BASE = import.meta.env.VITE_API_BASE ?? ''

async function post<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    const detail = await res.text().catch(() => '')
    const error = new Error(`Request failed (${res.status}): ${detail}`) as Error & { status?: number }
    error.status = res.status
    throw error
  }
  return res.json() as Promise<T>
}

export const api = {
  startSession: () => post<SessionStartResponse>('/api/session'),
  sendMessage: (sessionId: string, message: string) =>
    post<ChatResponse>('/api/chat', { session_id: sessionId, message }),
}
