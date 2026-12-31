import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import { AppRoutes } from '../App'
import { financeDoc, policyDoc } from '../test/handlers'
import { renderWithSession } from '../test/renderWithSession'
import { server } from '../test/setup'

const pdfFile = () => new File(['%PDF-1.4'], 'finance.pdf', { type: 'application/pdf' })

describe('DocumentsPage', () => {
  it('lists documents with version, status, roles and chunks', async () => {
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/documents' })

    const table = await screen.findByRole('table', { name: 'Indexed documents' })
    const row = within(table).getByRole('row', { name: /Refund Policy/ })
    expect(row).toHaveTextContent('v3')
    expect(row).toHaveTextContent('Current')
    expect(row).toHaveTextContent('15')
  })

  it('the file picker takes PDFs up to 5 MB', async () => {
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/documents' })

    const input = await screen.findByLabelText('Upload a policy document (.pdf, up to 5 MB)')
    expect(input).toHaveAttribute('accept', '.pdf,application/pdf')
  })

  it('admin uploads a document', async () => {
    let listed = [policyDoc]
    server.use(
      http.get('*/api/documents', () => HttpResponse.json(listed)),
      http.post('*/api/documents', async ({ request }) => {
        // jsdom's File loses its name on the way through Node's fetch, so only the part is
        // checked here; client.test.ts checks the filename on the FormData itself.
        const part = (await request.formData()).get('file')
        if (part === null || typeof part === 'string') {
          return HttpResponse.json({ detail: 'no file' }, { status: 400 })
        }
        listed = [policyDoc, financeDoc]
        return HttpResponse.json(
          { doc_id: 'finance-refund-controls', version: 'v1', chunks_indexed: 9 },
          { status: 201 },
        )
      }),
    )
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/documents' })
    await screen.findByRole('row', { name: /Refund Policy/ })

    await userEvent.setup().upload(screen.getByLabelText(/upload a policy document/i), pdfFile())

    expect(await screen.findByText(/Indexed 9 chunks/)).toBeInTheDocument()
    expect(await screen.findByRole('row', { name: /Finance Refund Controls/ })).toBeInTheDocument()
  })

  it('upload error shown', async () => {
    server.use(
      http.post('*/api/documents', () =>
        HttpResponse.json({ detail: 'missing PDF properties: EkoaDocId' }, { status: 400 }),
      ),
    )
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/documents' })

    await userEvent.setup().upload(screen.getByLabelText(/upload a policy document/i), pdfFile())

    expect(await screen.findByRole('alert')).toHaveTextContent('missing PDF properties: EkoaDocId')
  })
})
