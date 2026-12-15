import type { User } from '../api/types'

// sessionStorage, not localStorage: each browser tab can be logged in as a different role.
const KEY = 'ekoa.session'

export interface Session {
  token: string
  user: User
}

export function getSession(): Session | null {
  try {
    const raw = sessionStorage.getItem(KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<Session>
    return typeof parsed.token === 'string' && parsed.user ? (parsed as Session) : null
  } catch {
    return null
  }
}

export function setSession(session: Session): void {
  try {
    sessionStorage.setItem(KEY, JSON.stringify(session))
  } catch {
    // Storage unavailable (private mode, quota): the session lasts for this page only.
  }
}

export function clearSession(): void {
  try {
    sessionStorage.removeItem(KEY)
  } catch {
    // Nothing stored, nothing to clear.
  }
}
