import { clearSession, getSession } from '../auth/session'
import type {
  ChatResponse,
  DocumentSummary,
  IngestResult,
  LoginResponse,
  Role,
  RunReport,
  RunSummary,
} from './types'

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

export function login(username: Role): Promise<LoginResponse> {
  return apiFetch<LoginResponse>('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username }),
  })
}

export function uploadDocument(file: File): Promise<IngestResult> {
  const form = new FormData()
  // Name the part explicitly: the backend accepts only `.pdf` filenames.
  form.append('file', file, file.name)
  return apiFetch<IngestResult>('/api/documents', { method: 'POST', body: form })
}

export function listDocuments(): Promise<DocumentSummary[]> {
  return apiFetch<DocumentSummary[]>('/api/documents')
}

export function askQuestion(question: string): Promise<ChatResponse> {
  return apiFetch<ChatResponse>('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
}

export function listEvalRuns(): Promise<RunSummary[]> {
  return apiFetch<RunSummary[]>('/api/eval/runs')
}

export function getEvalRun(runId: string): Promise<RunReport> {
  return apiFetch<RunReport>(`/api/eval/runs/${encodeURIComponent(runId)}`)
}
