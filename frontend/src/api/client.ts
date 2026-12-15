import { clearSession, getSession } from '../auth/session'
import type { ChatResponse } from './types'

export class UnauthorizedError extends Error {
  constructor() {
    super('Your session has ended. Log in again.')
    this.name = 'UnauthorizedError'
  }
}

async function errorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown }
    if (typeof body.detail === 'string') return body.detail
  } catch {
    // Not JSON: fall through to the status line.
  }
  return `Request failed (${response.status})`
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  const session = getSession()
  if (session) headers.set('Authorization', `Bearer ${session.token}`)

  // Absolute URL: same origin in the browser, and required by fetch under test runners.
  const response = await fetch(new URL(path, window.location.origin), { ...init, headers })
  if (response.status === 401) {
    clearSession()
    throw new UnauthorizedError()
  }
  if (!response.ok) throw new Error(await errorDetail(response))
  return (await response.json()) as T
}

export function askQuestion(question: string): Promise<ChatResponse> {
  return apiFetch<ChatResponse>('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
}
