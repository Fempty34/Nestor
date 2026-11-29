export type LectureStatus = 'processing' | 'completed' | 'failed'
export type PipelineStepStatus = 'pending' | 'processing' | 'completed' | 'failed'

export interface Course {
  id: string
  name: string
}

export interface PipelineStep {
  id: 'transcription' | 'ocr' | 'latex'
  label: string
  status: PipelineStepStatus
  progress: number
}

export interface LectureJob {
  id: string
  title: string
  courseId: string
  sourceName: string
  status: LectureStatus
  progress: number
  createdAt: string
  updatedAt: string
  steps: PipelineStep[]
  error?: string
  pdfUrl: string | null
}

export interface UploadLecturePayload {
  courseId: string
  file: File
}
