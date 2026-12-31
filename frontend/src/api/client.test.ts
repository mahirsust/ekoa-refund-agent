import { afterEach, describe, expect, it, vi } from 'vitest'
import { getSession, setSession } from '../auth/session'
import { UnauthorizedError, apiFetch, uploadDocument } from './client'

afterEach(() => {
  vi.restoreAllMocks()
})

describe('api client', () => {
  it('uploadDocument sends the file as the "file" part with its name', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(Response.json({ doc_id: 'd', version: 'v1', chunks_indexed: 1 }))

    await uploadDocument(new File(['%PDF-1.4'], 'policy.pdf', { type: 'application/pdf' }))

    const [url, init = {}] = fetchSpy.mock.calls[0]
    expect(String(url)).toMatch(/\/api\/documents$/)
    expect(init.method).toBe('POST')
    const part = (init.body as FormData).get('file') as File
    expect(part.name).toBe('policy.pdf')
  })

  it('401 clears the session and throws UnauthorizedError', async () => {
    setSession({
      token: 't',
      user: { username: 'employee', display_name: 'Employee', role: 'employee' },
    })
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      Response.json({ detail: 'Not authenticated' }, { status: 401 }),
    )

    await expect(apiFetch('/api/auth/me')).rejects.toBeInstanceOf(UnauthorizedError)
    expect(getSession()).toBeNull()
  })

  it('other errors carry the backend detail, or the status when there is none', async () => {
    vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(Response.json({ detail: 'qdrant is unavailable' }, { status: 503 }))
      .mockResolvedValueOnce(new Response('oops', { status: 500 }))

    await expect(apiFetch('/api/chat')).rejects.toThrow('qdrant is unavailable')
    await expect(apiFetch('/api/chat')).rejects.toThrow('Request failed (500)')
  })
})
