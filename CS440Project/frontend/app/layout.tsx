import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'Breast Cancer Risk Assessment',
  description: 'Assessment using clinical biomarkers and machine learning',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
