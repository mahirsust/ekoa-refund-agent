import { http, HttpResponse } from 'msw'
import type { ChatResponse, Citation } from '../api/types'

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

export const handlers = [http.post('*/api/chat', () => HttpResponse.json(citedAnswer))]
