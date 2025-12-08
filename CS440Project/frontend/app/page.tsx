'use client'

import { useState } from 'react'

interface PredictionResult {
  classification: string
  confidence: number
  benign_probability: number
  malignant_probability: number
}

export default function Home() {
  const [radius, setRadius] = useState('14.00')
  const [texture, setTexture] = useState('19.00')
  const [perimeter, setPerimeter] = useState('92.00')
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          radius: parseFloat(radius),
          texture: parseFloat(texture),
          perimeter: parseFloat(perimeter),
        }),
      })

      if (!response.ok) {
        throw new Error('Prediction failed')
      }

      const data = await response.json()
      setResult(data)
    } catch (err) {
      setError('Unable to process request. Please ensure the backend is running.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="min-h-screen bg-[#faf7f4]">
      <header className="px-8 py-10 md:px-16 lg:px-24">
        <h1 className="font-serif text-4xl md:text-5xl font-medium text-[#2d2926] tracking-tight">
          Breast Cancer Risk
        </h1>
        <p className="mt-2 text-[#6b635b] text-lg">
          Assessment using clinical biomarkers and machine learning
        </p>
      </header>

      <div className="h-[2px] bg-gradient-to-r from-[#c9a078] via-[#d4b896] to-[#c9a078]" />

      <div className="bg-[#f5f0eb] min-h-[calc(100vh-180px)]">
        <div className="max-w-4xl mx-auto px-8 py-12 md:px-16">
          
          <div className="bg-white rounded-2xl shadow-sm border border-[#e8e2dc] p-8 md:p-10">
            <h2 className="font-serif text-2xl md:text-3xl font-medium text-[#2d2926] mb-2">
              Clinical Input
            </h2>
            <p className="text-[#8a817a] mb-8">
              Enter mean values from your clinical measurements
            </p>

            <form onSubmit={handleSubmit}>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-8 mb-8">
                <div>
                  <label className="block text-sm font-medium text-[#2d2926] mb-3">
                    Mean Radius
                  </label>
                  <div className="relative">
                    <input
                      type="number"
                      step="0.01"
                      value={radius}
                      onChange={(e) => setRadius(e.target.value)}
                      placeholder="17.99"
                      className="w-full px-14 py-4 bg-white border border-[#e0d8d0] rounded-xl
                               text-[#2d2926] placeholder-[#b8b0a8] text-center text-lg font-medium
                               focus:outline-none focus:border-[#c9a078] focus:ring-2 focus:ring-[#c9a078]/20
                               transition-smooth"
                      required
                    />
                    <button
                      type="button"
                      onClick={() => setRadius(prev => Math.max(0, (parseFloat(prev) || 0) - 0.5).toFixed(2))}
                      className="absolute left-2 top-1/2 -translate-y-1/2 w-10 h-10 flex items-center justify-center
                               rounded-lg text-[#8a817a] hover:bg-[#f5f0eb] hover:text-[#2d2926] 
                               active:bg-[#e8e2dc] transition-smooth"
                    >
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M20 12H4" />
                      </svg>
                    </button>
                    <button
                      type="button"
                      onClick={() => setRadius(prev => ((parseFloat(prev) || 0) + 0.5).toFixed(2))}
                      className="absolute right-2 top-1/2 -translate-y-1/2 w-10 h-10 flex items-center justify-center
                               rounded-lg text-[#8a817a] hover:bg-[#f5f0eb] hover:text-[#2d2926] 
                               active:bg-[#e8e2dc] transition-smooth"
                    >
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                      </svg>
                    </button>
                  </div>
                  <span className="text-xs text-[#a09890] mt-2 block text-center">micrometers</span>
                </div>

                <div>
                  <label className="block text-sm font-medium text-[#2d2926] mb-3">
                    Mean Texture
                  </label>
                  <div className="relative">
                    <input
                      type="number"
                      step="0.01"
                      value={texture}
                      onChange={(e) => setTexture(e.target.value)}
                      placeholder="10.38"
                      className="w-full px-14 py-4 bg-white border border-[#e0d8d0] rounded-xl
                               text-[#2d2926] placeholder-[#b8b0a8] text-center text-lg font-medium
                               focus:outline-none focus:border-[#c9a078] focus:ring-2 focus:ring-[#c9a078]/20
                               transition-smooth"
                      required
                    />
                    <button
                      type="button"
                      onClick={() => setTexture(prev => Math.max(0, (parseFloat(prev) || 0) - 0.5).toFixed(2))}
                      className="absolute left-2 top-1/2 -translate-y-1/2 w-10 h-10 flex items-center justify-center
                               rounded-lg text-[#8a817a] hover:bg-[#f5f0eb] hover:text-[#2d2926] 
                               active:bg-[#e8e2dc] transition-smooth"
                    >
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M20 12H4" />
                      </svg>
                    </button>
                    <button
                      type="button"
                      onClick={() => setTexture(prev => ((parseFloat(prev) || 0) + 0.5).toFixed(2))}
                      className="absolute right-2 top-1/2 -translate-y-1/2 w-10 h-10 flex items-center justify-center
                               rounded-lg text-[#8a817a] hover:bg-[#f5f0eb] hover:text-[#2d2926] 
                               active:bg-[#e8e2dc] transition-smooth"
                    >
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                      </svg>
                    </button>
                  </div>
                  <span className="text-xs text-[#a09890] mt-2 block text-center">grayscale units</span>
                </div>

                <div>
                  <label className="block text-sm font-medium text-[#2d2926] mb-3">
                    Mean Perimeter
                  </label>
                  <div className="relative">
                    <input
                      type="number"
                      step="0.01"
                      value={perimeter}
                      onChange={(e) => setPerimeter(e.target.value)}
                      placeholder="122.80"
                      className="w-full px-14 py-4 bg-white border border-[#e0d8d0] rounded-xl
                               text-[#2d2926] placeholder-[#b8b0a8] text-center text-lg font-medium
                               focus:outline-none focus:border-[#c9a078] focus:ring-2 focus:ring-[#c9a078]/20
                               transition-smooth"
                      required
                    />
                    <button
                      type="button"
                      onClick={() => setPerimeter(prev => Math.max(0, (parseFloat(prev) || 0) - 1).toFixed(2))}
                      className="absolute left-2 top-1/2 -translate-y-1/2 w-10 h-10 flex items-center justify-center
                               rounded-lg text-[#8a817a] hover:bg-[#f5f0eb] hover:text-[#2d2926] 
                               active:bg-[#e8e2dc] transition-smooth"
                    >
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M20 12H4" />
                      </svg>
                    </button>
                    <button
                      type="button"
                      onClick={() => setPerimeter(prev => ((parseFloat(prev) || 0) + 1).toFixed(2))}
                      className="absolute right-2 top-1/2 -translate-y-1/2 w-10 h-10 flex items-center justify-center
                               rounded-lg text-[#8a817a] hover:bg-[#f5f0eb] hover:text-[#2d2926] 
                               active:bg-[#e8e2dc] transition-smooth"
                    >
                      <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                      </svg>
                    </button>
                  </div>
                  <span className="text-xs text-[#a09890] mt-2 block text-center">micrometers</span>
                </div>
              </div>

              <button
                type="submit"
                disabled={loading}
                className="w-full py-4 bg-[#2d2926] text-white font-medium rounded-lg
                         hover:bg-[#3d3936] active:bg-[#1d1916]
                         disabled:opacity-50 disabled:cursor-not-allowed
                         transition-smooth"
              >
                {loading ? 'Analyzing...' : 'Assess Risk'}
              </button>
            </form>

            {error && (
              <div className="mt-6 p-4 bg-red-50 border border-red-200 rounded-lg text-red-700 text-sm">
                {error}
              </div>
            )}

            {result && (
              <div className="mt-8 animate-fade-in">
                <div className="h-[1px] bg-[#e8e2dc] mb-8" />
                
                <h3 className="font-serif text-xl font-medium text-[#2d2926] mb-6">
                  Assessment Result
                </h3>

                <div className={`p-6 rounded-xl mb-6 ${
                  result.classification === 'Benign' 
                    ? 'bg-emerald-50 border border-emerald-200' 
                    : 'bg-rose-50 border border-rose-200'
                }`}>
                  <div className="flex items-center justify-between">
                    <div>
                      <p className="text-sm text-[#6b635b] mb-1">Classification</p>
                      <p className={`text-2xl font-serif font-semibold ${
                        result.classification === 'Benign' 
                          ? 'text-emerald-700' 
                          : 'text-rose-700'
                      }`}>
                        {result.classification}
                      </p>
                    </div>
                    <div className="text-right">
                      <p className="text-sm text-[#6b635b] mb-1">Confidence</p>
                      <p className={`text-2xl font-semibold ${
                        result.classification === 'Benign' 
                          ? 'text-emerald-700' 
                          : 'text-rose-700'
                      }`}>
                        {(result.confidence * 100).toFixed(1)}%
                      </p>
                    </div>
                  </div>
                </div>

                <div className="space-y-4">
                  <div>
                    <div className="flex justify-between text-sm mb-2">
                      <span className="text-[#6b635b]">Benign Probability</span>
                      <span className="font-medium text-emerald-600">
                        {(result.benign_probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="progress-bar">
                      <div 
                        className="progress-fill bg-emerald-500"
                        style={{ width: `${result.benign_probability * 100}%` }}
                      />
                    </div>
                  </div>
                  
                  <div>
                    <div className="flex justify-between text-sm mb-2">
                      <span className="text-[#6b635b]">Malignant Probability</span>
                      <span className="font-medium text-rose-600">
                        {(result.malignant_probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="progress-bar">
                      <div 
                        className="progress-fill bg-rose-500"
                        style={{ width: `${result.malignant_probability * 100}%` }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="mt-10 px-2">
            <h3 className="font-serif text-xl font-medium text-[#2d2926] mb-4">
              About This Tool
            </h3>
            <p className="text-[#6b635b] leading-relaxed mb-8">
              This assessment uses a Gaussian Naive Bayes classifier trained on clinical data to provide risk 
              stratification based on nuclear feature measurements. Results are for informational purposes and should 
              not replace professional medical evaluation.
            </p>

            <h3 className="font-serif text-xl font-medium text-[#2d2926] mb-4">
              Measurement Guidance
            </h3>
            <ul className="space-y-3 text-[#6b635b]">
              <li className="flex items-start">
                <span className="text-[#c9a078] mr-3">•</span>
                <span>
                  <strong className="text-[#2d2926]">Mean Radius:</strong> Average distance from center to perimeter
                </span>
              </li>
              <li className="flex items-start">
                <span className="text-[#c9a078] mr-3">•</span>
                <span>
                  <strong className="text-[#2d2926]">Mean Texture:</strong> Standard deviation of grayscale values
                </span>
              </li>
              <li className="flex items-start">
                <span className="text-[#c9a078] mr-3">•</span>
                <span>
                  <strong className="text-[#2d2926]">Mean Perimeter:</strong> Average perimeter measurement
                </span>
              </li>
            </ul>
          </div>

          <div className="mt-10 p-4 bg-[#f0ebe5] rounded-lg border border-[#e0d8d0]">
            <p className="text-sm text-[#8a817a] text-center">
              This tool is for educational purposes only. Always consult a healthcare professional for medical advice.
            </p>
          </div>
        </div>
      </div>
    </main>
  )
}
