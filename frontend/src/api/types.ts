// Hand-written mirrors of the backend's JSON shapes (generated from OpenAPI in a later slice).

export type Role = 'employee' | 'support_agent' | 'finance_manager' | 'admin'

export interface User {
  username: string
  display_name: string
  role: Role
}

export interface Citation {
  n: number
  chunk_id: string
  clause_id: string
  doc_title: string
  version: string
  section_path: string[]
  text: string
}

export interface ChatResponse {
  answer: string
  declined: boolean
  intent: 'question' | 'action'
  citations: Citation[]
}

export interface LoginResponse {
  access_token: string
  token_type: 'bearer'
  user: User
}

export interface IngestResult {
  doc_id: string
  version: string
  chunks_indexed: number
}

export interface DocumentSummary {
  doc_id: string
  title: string
  version: string
  is_current: boolean
  allowed_roles: string[]
  chunk_count: number
}
