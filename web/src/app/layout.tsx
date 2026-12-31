import type { Metadata, Viewport } from 'next';
import { IBM_Plex_Sans } from 'next/font/google';
import './globals.css';

/* GFS Didot — used only for wordmark and section titles (PROJECT_PLAN.md §11.3)
   GFS Didot is not on Google Fonts; we use a local fallback stack in globals.css.
   Here we configure IBM Plex Sans for body/data with tabular numbers. */
const ibmPlexSans = IBM_Plex_Sans({
  subsets: ['latin'],
  variable: '--font-body',
  display: 'swap',
  weight: ['400', '500', '600', '700'],
});

export const metadata: Metadata = {
  title: 'Tyche',
  description: 'GPU-accelerated multi-asset Monte Carlo risk and stress-testing engine',
};

export const viewport: Viewport = {
  themeColor: [
    { media: '(prefers-color-scheme: light)', color: '#E9EDF0' },
    { media: '(prefers-color-scheme: dark)', color: '#13233A' },
  ],
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={`${ibmPlexSans.variable} font-body`}>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
      </head>
      <body className="min-h-screen bg-bg text-ink antialiased">
        {children}
      </body>
    </html>
  );
}