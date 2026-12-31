import { type ChangeEvent, useEffect, useState } from 'react'
import { listDocuments, uploadDocument } from '../api/client'
import type { DocumentSummary } from '../api/types'
import { useUnauthorizedRedirect } from '../auth/useUnauthorizedRedirect'

const ROLE_LABELS: Record<string, string> = {
  employee: 'Employee',
  support_agent: 'Support agent',
  finance_manager: 'Finance manager',
  admin: 'Admin',
}

export function DocumentsPage() {
  const handleUnauthorized = useUnauthorizedRedirect()
  const [documents, setDocuments] = useState<DocumentSummary[] | null>(null)
  const [reloadKey, setReloadKey] = useState(0)
  const [uploading, setUploading] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let ignore = false
    listDocuments()
      .then((docs) => {
        if (!ignore) setDocuments(docs)
      })
      .catch((err: unknown) => {
        if (ignore || handleUnauthorized(err)) return
        setError(err instanceof Error ? err.message : 'Could not load documents.')
      })
    return () => {
      ignore = true
    }
  }, [reloadKey, handleUnauthorized])

  async function onFile(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget
    const file = input.files?.[0]
    if (!file) return
    setUploading(true)
    setMessage(null)
    setError(null)
    try {
      const result = await uploadDocument(file)
      setMessage(`Indexed ${result.chunks_indexed} chunks from ${result.doc_id} ${result.version}.`)
      setReloadKey((k) => k + 1)
    } catch (err) {
      if (!handleUnauthorized(err)) {
        setError(err instanceof Error ? err.message : 'Upload failed. Try again.')
      }
    } finally {
      setUploading(false)
      input.value = ''
    }
  }

  return (
    <main className="mx-auto max-w-6xl px-6 py-8">
      <h1 className="font-serif text-3xl font-semibold tracking-tight text-ink">Documents</h1>
      <p className="mt-1 max-w-[68ch] text-muted">
        Uploading a new version of a document retires the previous one from answers.
      </p>

      <div className="mt-6 rounded-md border border-dashed border-rule bg-panel p-4">
        <label htmlFor="upload" className="block text-sm font-semibold text-ink">
          Upload a policy document (.pdf, up to 5 MB)
        </label>
        <input
          id="upload"
          type="file"
          accept=".pdf,application/pdf"
          disabled={uploading}
          onChange={onFile}
          className="mt-2 block text-sm text-muted file:mr-3 file:rounded-md file:border-0 file:bg-accent file:px-4 file:py-2 file:font-semibold file:text-white hover:file:bg-accent-deep"
        />
        <div aria-live="polite" className="mt-3 text-sm">
          {uploading && <p className="text-muted">Indexing…</p>}
          {message && <p className="text-ink">{message}</p>}
        </div>
        {error && (
          <p role="alert" className="mt-3 rounded-md border border-danger/40 bg-danger/5 px-4 py-3 text-sm text-danger">
            {error}
          </p>
        )}
      </div>

      {documents && documents.length === 0 && (
        <p className="mt-8 text-muted">No documents are indexed yet. Upload one to start.</p>
      )}
      {documents && documents.length > 0 && (
        <table className="mt-8 w-full border-collapse text-left text-sm">
          <caption className="sr-only">Indexed documents</caption>
          <thead className="border-b border-rule text-muted">
            <tr>
              <th scope="col" className="py-2 pr-4 font-semibold">Title</th>
              <th scope="col" className="py-2 pr-4 font-semibold">Version</th>
              <th scope="col" className="py-2 pr-4 font-semibold">Status</th>
              <th scope="col" className="py-2 pr-4 font-semibold">Who can see it</th>
              <th scope="col" className="py-2 text-right font-semibold">Clauses</th>
            </tr>
          </thead>
          <tbody>
            {documents.map((d) => (
              <tr key={`${d.doc_id}:${d.version}`} className="border-b border-rule">
                <th scope="row" className="py-3 pr-4 font-serif text-base font-semibold text-ink">
                  {d.title}
                </th>
                <td className="py-3 pr-4">{d.version}</td>
                <td className="py-3 pr-4">
                  {d.is_current ? (
                    <span className="text-ink">Current</span>
                  ) : (
                    <span className="text-muted">Retired</span>
                  )}
                </td>
                <td className="py-3 pr-4 text-muted">
                  {d.allowed_roles.map((r) => ROLE_LABELS[r] ?? r).join(', ')}
                </td>
                <td className="py-3 text-right tabular-nums">{d.chunk_count}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </main>
  )
}
