import { http, HttpResponse } from 'msw'
import type {
  ChatResponse,
  Citation,
  DocumentSummary,
  IngestResult,
  LoginResponse,
  Role,
} from '../api/types'

export const evidenceCitation: Citation = {
  n: 1,
  chunk_id: 'c-34',
  clause_id: '§3.4',
  doc_title: 'Refund Policy',
  version: 'v3',
  section_path: ['§3 Damaged items', '§3.4 Evidence'],
  text: 'Refunds for damaged items require a photo of the damage taken within 7 days of delivery.',
}

export const windowCitation: Citation = {
  n: 2,
  chunk_id: 'c-21',
  clause_id: '§2.1',
  doc_title: 'Refund Policy',
  version: 'v3',
  section_path: ['§2 Refund window', '§2.1 Standard window'],
  text: 'Customers may request a refund within 30 days of the delivery date.',
}

export const citedAnswer: ChatResponse = {
  answer: 'Damaged items need a photo taken within 7 days of delivery [1]. The window is 30 days [2].',
  declined: false,
  intent: 'question',
  citations: [evidenceCitation, windowCitation],
}

export const declinedAnswer: ChatResponse = {
  answer: "I couldn't find this in the documents you have access to.",
  declined: true,
  intent: 'question',
  citations: [],
}

const DISPLAY: Record<Role, string> = {
  employee: 'Employee',
  support_agent: 'Support agent',
  finance_manager: 'Finance manager',
  admin: 'Admin',
}

export const policyDoc: DocumentSummary = {
  doc_id: 'refund-policy',
  title: 'Refund Policy',
  version: 'v3',
  is_current: true,
  allowed_roles: ['employee', 'support_agent', 'finance_manager', 'admin'],
  chunk_count: 15,
}

export const financeDoc: DocumentSummary = {
  doc_id: 'finance-refund-controls',
  title: 'Finance Refund Controls',
  version: 'v1',
  is_current: true,
  allowed_roles: ['finance_manager', 'admin'],
  chunk_count: 6,
}

export const handlers = [
  http.post('*/api/chat', () => HttpResponse.json(citedAnswer)),
  http.post('*/api/auth/login', async ({ request }) => {
    const { username } = (await request.json()) as { username: Role }
    const body: LoginResponse = {
      access_token: `token-${username}`,
      token_type: 'bearer',
      user: { username, display_name: DISPLAY[username], role: username },
    }
    return HttpResponse.json(body)
  }),
  http.get('*/api/documents', () => HttpResponse.json([policyDoc])),
  http.post('*/api/documents', () => {
    const body: IngestResult = { doc_id: 'refund-policy', version: 'v3', chunks_indexed: 9 }
    return HttpResponse.json(body, { status: 201 })
  }),
]
