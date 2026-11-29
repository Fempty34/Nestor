import type { Course, LectureJob, UploadLecturePayload } from '@/types/lecture'

export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1'
export const USE_MOCK_DATA = process.env.NEXT_PUBLIC_USE_MOCKS === 'true'

export interface UploadLectureResponse { job: LectureJob }
export interface LecturesResponse { lectures: LectureJob[] }
export interface CoursesResponse { courses: Course[] }

const courses: Course[] = [
  { id: 'math-analysis', name: 'Mathematical Analysis' },
  { id: 'linear-algebra', name: 'Linear Algebra' },
  { id: 'discrete-math', name: 'Discrete Math' },
]
const stepLabels = [
  { id: 'transcription' as const, label: 'Audio transcription' },
  { id: 'ocr' as const, label: 'Board OCR & extraction' },
  { id: 'latex' as const, label: 'LaTeX synthesis' },
]
const initialJobs: LectureJob[] = [
  { id: 'job-104', title: 'Lecture 4: Riemann Theorem', courseId: 'math-analysis', sourceName: 'lecture-04.mp4', status: 'processing', progress: 75, createdAt: '2026-03-18T12:10:00Z', updatedAt: new Date().toISOString(), pdfUrl: null, steps: [ { ...stepLabels[0], status: 'completed', progress: 100 }, { ...stepLabels[1], status: 'completed', progress: 100 }, { ...stepLabels[2], status: 'processing', progress: 25 } ] },
  { id: 'job-105', title: 'Lecture 5: Topology Basics', courseId: 'math-analysis', sourceName: 'lecture-05.mkv', status: 'processing', progress: 35, createdAt: '2026-03-18T12:13:00Z', updatedAt: new Date().toISOString(), pdfUrl: null, steps: [ { ...stepLabels[0], status: 'completed', progress: 100 }, { ...stepLabels[1], status: 'processing', progress: 5 }, { ...stepLabels[2], status: 'pending', progress: 0 } ] },
  { id: 'job-103', title: 'Lecture 3: Darboux Integral', courseId: 'math-analysis', sourceName: 'lecture-03.mp4', status: 'completed', progress: 100, createdAt: '2026-03-17T09:00:00Z', updatedAt: new Date().toISOString(), pdfUrl: null, steps: stepLabels.map((step) => ({ ...step, status: 'completed' as const, progress: 100 })) },
  { id: 'job-102', title: 'Lecture 2: Differential Equations', courseId: 'linear-algebra', sourceName: 'lecture-02.mp4', status: 'failed', progress: 12, createdAt: '2026-03-16T10:00:00Z', updatedAt: new Date().toISOString(), pdfUrl: null, error: 'Audio transcription failed. The source file may be damaged.', steps: [ { ...stepLabels[0], status: 'failed', progress: 12 }, { ...stepLabels[1], status: 'pending', progress: 0 }, { ...stepLabels[2], status: 'pending', progress: 0 } ] },
]
let jobs = initialJobs
let mockTick = 0
const delay = (ms = 350) => new Promise((resolve) => setTimeout(resolve, ms))

function createMockPdf(title: string) {
  const printableTitle = title.replace(/[^\x20-\x7e]/g, ' ').replace(/[()\\]/g, ' ')
  const stream = `BT\n/F1 18 Tf\n72 720 Td\n(${printableTitle}) Tj\nET\n`
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
    `<< /Length ${new TextEncoder().encode(stream).length} >>\nstream\n${stream}endstream`,
  ]
  let document = '%PDF-1.4\n'
  const offsets = [0]
  for (const [index, object] of objects.entries()) {
    offsets.push(new TextEncoder().encode(document).length)
    document += `${index + 1} 0 obj\n${object}\nendobj\n`
  }
  const xrefOffset = new TextEncoder().encode(document).length
  document += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`
  document += offsets.slice(1).map((offset) => `${String(offset).padStart(10, '0')} 00000 n \n`).join('')
  document += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF`
  return new Blob([document], { type: 'application/pdf' })
}

function savePdf(blob: Blob, fileName: string) {
  const objectUrl = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = objectUrl
  anchor.download = fileName.endsWith('.pdf') ? fileName : `${fileName}.pdf`
  anchor.click()
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000)
}

export async function getCourses(): Promise<CoursesResponse> {
  if (USE_MOCK_DATA) { await delay(120); return { courses } }
  const response = await fetch(`${API_BASE_URL}/courses`, { cache: 'no-store' })
  if (!response.ok) throw new Error('Unable to load courses')
  return response.json() as Promise<CoursesResponse>
}

export async function getLectures(): Promise<LecturesResponse> {
  if (USE_MOCK_DATA) {
    await delay(180)
    mockTick += 1
    jobs = jobs.map((job) => {
      if (job.status !== 'processing' || job.progress >= 100) return job
      const progress = Math.min(100, job.progress + (mockTick % 3 === 0 ? 3 : 1))
      const activeIndex = Math.min(2, Math.floor(progress / 34))
      const status = progress === 100 ? 'completed' as const : 'processing' as const
      return { ...job, status, progress, updatedAt: new Date().toISOString(), steps: job.steps.map((step, index) => ({ ...step, status: progress === 100 || index < activeIndex ? 'completed' as const : index === activeIndex ? 'processing' as const : 'pending' as const, progress: progress === 100 || index < activeIndex ? 100 : index === activeIndex ? progress % 34 * 3 : 0 })) }
    })
    return { lectures: jobs }
  }
  const response = await fetch(`${API_BASE_URL}/lectures`, { cache: 'no-store' })
  if (!response.ok) throw new Error('Unable to load lectures')
  return response.json() as Promise<LecturesResponse>
}

export async function uploadLecture(payload: UploadLecturePayload): Promise<UploadLectureResponse> {
  if (USE_MOCK_DATA) {
    await delay(700)
    const { file, courseId } = payload
    const sourceName = file.name
    const job: LectureJob = { id: `job-${Date.now()}`, title: sourceName.replace(/\.(mp4|mkv|mov|webm)$/i, '').replace(/[-_]+/g, ' '), courseId, sourceName, status: 'processing', progress: 2, createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), pdfUrl: null, steps: stepLabels.map((step, index) => ({ ...step, status: index === 0 ? 'processing' : 'pending', progress: 0 })) }
    jobs = [job, ...jobs]
    return { job }
  }
  const formData = new FormData()
  formData.append('course_id', payload.courseId)
  formData.append('file', payload.file)
  const response = await fetch(`${API_BASE_URL}/lectures`, { method: 'POST', body: formData })
  if (!response.ok) throw new Error('Lecture upload failed')
  return response.json() as Promise<UploadLectureResponse>
}

export async function downloadLecturePdf(lectureId: string): Promise<void> {
  if (USE_MOCK_DATA) {
    await delay(250)
    const job = jobs.find((item) => item.id === lectureId)
    if (!job || job.status !== 'completed') throw new Error('Completed lecture PDF is unavailable')
    savePdf(createMockPdf(job.title), `${job.title}.pdf`)
    return
  }
  const response = await fetch(`${API_BASE_URL}/lectures/${encodeURIComponent(lectureId)}/pdf`, { cache: 'no-store' })
  if (!response.ok) throw new Error('Unable to download lecture PDF')
  savePdf(await response.blob(), `${lectureId}.pdf`)
}

export async function replaceLecture(lectureId: string, formData: FormData): Promise<UploadLectureResponse> {
  if (USE_MOCK_DATA) {
    await delay(500)
    const previous = jobs.find((job) => job.id === lectureId)
    if (!previous) throw new Error('Lecture not found')
    const file = formData.get('file')
    if (!(file instanceof File)) throw new Error('Replacement video is required')
    const job: LectureJob = { ...previous, sourceName: file.name, title: file.name.replace(/\.(mp4|mkv|mov|webm)$/i, '').replace(/[-_]+/g, ' '), status: 'processing', progress: 0, pdfUrl: null, error: undefined, updatedAt: new Date().toISOString(), steps: stepLabels.map((step, index) => ({ ...step, status: index === 0 ? 'processing' : 'pending', progress: 0 })) }
    jobs = jobs.map((item) => item.id === lectureId ? job : item)
    return { job }
  }
  const response = await fetch(`${API_BASE_URL}/lectures/${encodeURIComponent(lectureId)}/replace`, { method: 'POST', body: formData })
  if (!response.ok) throw new Error('Unable to replace lecture source')
  return response.json() as Promise<UploadLectureResponse>
}

export async function retryLecture(lectureId: string): Promise<UploadLectureResponse> {
  if (USE_MOCK_DATA) {
    await delay(400)
    const previous = jobs.find((job) => job.id === lectureId)
    if (!previous) throw new Error('Lecture not found')
    const job: LectureJob = { ...previous, status: 'processing', progress: 0, pdfUrl: null, error: undefined, updatedAt: new Date().toISOString(), steps: stepLabels.map((step, index) => ({ ...step, status: index === 0 ? 'processing' : 'pending', progress: 0 })) }
    jobs = jobs.map((item) => item.id === lectureId ? job : item)
    return { job }
  }
  const response = await fetch(`${API_BASE_URL}/lectures/${encodeURIComponent(lectureId)}/retry`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) })
  if (!response.ok) throw new Error('Unable to retry lecture')
  return response.json() as Promise<UploadLectureResponse>
}
