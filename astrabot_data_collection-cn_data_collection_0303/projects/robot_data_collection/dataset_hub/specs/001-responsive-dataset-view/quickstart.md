# Quickstart Guide: Responsive Dataset View Development

**Feature**: 001-responsive-dataset-view
**Date**: 2025-10-23
**Purpose**: Developer guide for local development, testing, and performance profiling

## Prerequisites

Before starting development on this feature:

- Node.js 20+ and npm installed
- Docker and docker-compose (for backend services)
- Git repository cloned and on branch `001-responsive-dataset-view`
- Access to sample parquet datasets for testing

---

## 1. Initial Setup

### 1.1 Install Dependencies

```bash
cd frontend

# Install Apache ECharts and React wrapper
npm install echarts echarts-for-react

# Optional: Install react-use for useMediaQuery hook (or use custom implementation)
npm install react-use

# Verify TypeScript types are available
npm list @types/react echarts
```

**Expected Output**:
```
├── echarts@5.5.0
├── echarts-for-react@3.0.2
└── react-use@17.5.0 (if installed)
```

### 1.2 Start Development Environment

```bash
# Terminal 1: Start backend services (FastAPI, Redis, LakeFS)
cd /home/cc/codes/code/projects/robot_data_collection/dataset_hub
docker-compose up

# Terminal 2: Start Next.js frontend
cd frontend
npm run dev
```

**Verify Setup**:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000/docs
- Backend health: http://localhost:8000/health

###1.3 Load Sample Data

Ensure you have sample parquet files in your test dataset:

```bash
# Check available datasets
curl http://localhost:8000/api/v1/datasets

# Verify parquet data exists for an episode
curl http://localhost:8000/api/v1/dataset/your-dataset-path/episodes/0
```

---

## 2. Testing Responsive Design

### 2.1 Browser DevTools Method

**Chrome DevTools** (recommended for development):

1. Open dataset page: http://localhost:3000/dataset/your-dataset-path
2. Open DevTools (F12 or Cmd+Opt+I)
3. Click "Toggle device toolbar" (Cmd+Shift+M)
4. Select device presets or custom dimensions

**Test Breakpoints**:
```
Mobile:  375px × 667px  (iPhone SE)
         390px × 844px  (iPhone 14 Pro)
         360px × 800px  (Android)

Tablet:  768px × 1024px (iPad)
         820px × 1180px (iPad Air)
         1024px × 768px (iPad landscape)

Desktop: 1280px × 720px (Laptop)
         1920px × 1080px (Desktop)
         2560px × 1440px (Large monitor)
```

**What to Verify**:
- ✅ Sidebar auto-collapses at <768px
- ✅ Mobile overlay navigation appears when menu icon clicked
- ✅ Layout transitions smoothly without flicker
- ✅ No horizontal scrollbars at any breakpoint
- ✅ Touch-friendly controls (44px minimum tap targets)

### 2.2 Real Device Testing

**iOS Safari** (real iPhone/iPad):

```bash
# Make development server accessible on local network
# frontend/package.json:
"dev": "next dev --turbopack -H 0.0.0.0"

# Restart dev server
npm run dev

# Access from mobile device
http://<your-computer-ip>:3000/dataset/your-dataset-path
```

**Android Chrome** (real Android device):
- Same process as iOS
- Ensure firewall allows port 3000

**Test Checklist**:
- [ ] Pinch-to-zoom works on chart
- [ ] Two-finger pan works on chart
- [ ] Tap targets are easy to hit
- [ ] Overlay navigation swipes smoothly
- [ ] No accidental zoom when scrolling
- [ ] Charts render without performance issues

### 2.3 Automated Responsive Tests

```bash
# Run Playwright E2E tests for responsive behavior
npm run test:e2e -- tests/integration/dataset-view-responsive.spec.ts

# Run specific breakpoint test
npm run test:e2e -- --grep "mobile breakpoint"
```

**Example Test Structure**:
```typescript
// tests/integration/dataset-view-responsive.spec.ts
test('sidebar collapses on mobile', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 667 });
  await page.goto('/dataset/test-dataset');

  // Sidebar should be hidden by default on mobile
  const sidebar = page.locator('[data-testid="dataset-sidebar"]');
  await expect(sidebar).not.toBeVisible();

  // Click menu toggle
  await page.click('[data-testid="mobile-menu-toggle"]');

  // Overlay should appear
  await expect(sidebar).toBeVisible();
});
```

---

## 3. Testing Data Visualization

### 3.1 Load Test Dataset

Prepare parquet files with varying sizes:

```bash
# Small dataset (1k points) - for development
/datasets/test/small/episode_0/data.parquet

# Medium dataset (10k points) - for functional testing
/datasets/test/medium/episode_0/data.parquet

# Large dataset (100k points) - for performance testing
/datasets/test/large/episode_0/data.parquet
```

### 3.2 Test ECharts Integration

1. Navigate to dataset episode with parquet data
2. Open browser console
3. Verify ECharts is loaded:

```javascript
// Check if ECharts is available
console.log(window.echarts); // Should show ECharts object

// Check chart instance
const chartElement = document.querySelector('[data-chart-id="timeseries-plot"]');
console.log(chartElement); // Should show canvas element
```

4. Test zoom/pan controls:
   - Mouse wheel over chart → zoom in/out
   - Click and drag → pan left/right
   - Slider at bottom → zoom to specific range

5. Test column selection:
   - Open column selector panel
   - Toggle column checkboxes
   - Verify chart updates immediately

### 3.3 Performance Profiling

**Chrome DevTools Performance Tab**:

1. Open DevTools → Performance tab
2. Click "Record" (circle icon)
3. Perform actions:
   - Load episode with 100k points
   - Zoom in/out 5 times
   - Pan across timeline
   - Toggle column selection
4. Stop recording
5. Analyze metrics:

**Target Metrics**:
```
Initial chart render:  <500ms
Zoom operation:        <100ms
Pan operation:         <100ms
Column toggle:         <200ms
Frame rate:            60 FPS (no drops)
```

**Memory Profiling**:

1. DevTools → Memory tab
2. Take heap snapshot before loading chart
3. Load chart with 100k points
4. Take another heap snapshot
5. Compare: memory increase should be <50MB

### 3.4 Network Performance

```bash
# Throttle network to simulate mobile 4G
# DevTools → Network tab → Throttling → Fast 3G

# Measure parquet file load time
# Should be <2s for files <5MB
```

---

## 4. Manual Testing Scenarios

### Scenario 1: Mobile Dataset Review

```
Device: iPhone (375px width)
Goal: Navigate and review episodes on mobile

Steps:
1. Open dataset on mobile
2. Verify focused view (only episode content visible)
3. Tap menu icon → sidebar overlay appears
4. Select different episode
5. Sidebar auto-closes, new episode loads
6. Swipe left on overlay → closes sidebar
7. Pinch chart to zoom
8. Pan to explore zoomed region
9. Reset zoom button works

Pass Criteria:
✅ All controls are touch-friendly
✅ No horizontal scroll
✅ Chart is fully visible
✅ Performance is smooth (no lag)
```

### Scenario 2: Tablet Data Analysis

```
Device: iPad (820px width)
Goal: Analyze dataset with selective column plotting

Steps:
1. Open dataset on tablet
2. Sidebar is collapsed (icons only)
3. Tap sidebar toggle → expands to show episode list
4. Select episode with 30+ data columns
5. Open column selector
6. Search for "joint_position"
7. Select 5 columns
8. Verify chart shows only selected columns
9. Zoom into time window (frames 100-200)
10. Toggle column visibility in legend
11. Reset zoom
12. Navigate to next episode
13. Verify column selection persists

Pass Criteria:
✅ Column search works
✅ Chart updates reflect selection immediately
✅ Zoom/pan is smooth
✅ Selection persists across episodes
```

### Scenario 3: Desktop High-Performance Analysis

```
Device: Desktop (1920px width)
Goal: Analyze large dataset (100k points) with zoom

Steps:
1. Open dataset with 100k data points
2. Verify chart loads in <2s
3. Verify downsampling is active (check console logs)
4. Mouse wheel zoom into small region (1% of timeline)
5. Drag to pan across timeline
6. Use slider to select specific time range
7. Hover over data points → tooltips show precise values
8. Select different columns
9. Verify chart re-renders quickly (<500ms)
10. Reset zoom
11. Measure frame rate (should be 60 FPS)

Pass Criteria:
✅ No performance degradation with 100k points
✅ Zoom/pan is instant (<100ms)
✅ Chart is responsive to all interactions
✅ Memory usage stable (<200MB)
```

---

## 5. Development Workflow

### 5.1 Component Development Order

Follow this order to minimize integration issues:

```
1. useMediaQuery hook
   └── Test: Unit tests for breakpoint detection

2. ResponsiveSidebar component
   └── Test: Responsive layout tests

3. useColumnSelection hook
   └── Test: Unit tests for state management + persistence

4. DataColumnSelector component
   └── Test: Component tests for UI interactions

5. useEChartsZoom hook
   └── Test: Unit tests for zoom/pan logic

6. TimeSeriesPlot component (ECharts migration)
   └── Test: Component tests + visual regression

7. Integration: Update ParquetDataVisualization
   └── Test: E2E tests for full user journeys

8. Integration: Update dataset page.tsx
   └── Test: E2E responsive tests
```

### 5.2 Running Tests

```bash
# Unit tests (hooks, utilities)
npm run test:unit

# Component tests (React components)
npm run test:components

# E2E tests (full user journeys)
npm run test:e2e

# Watch mode for TDD
npm run test:watch

# Coverage report
npm run test:coverage
```

### 5.3 Linting and Type Checking

```bash
# Run ESLint
npm run lint

# Fix auto-fixable issues
npm run lint:fix

# TypeScript type checking
npm run type-check

# Pre-commit checks (lint + types + tests)
npm run precommit
```

### 5.4 Performance Benchmarking

```bash
# Lighthouse CI (measures bundle size, performance)
npm run lighthouse

# Bundle size analysis
npm run analyze

# React DevTools Profiler
# Open DevTools → Profiler tab → Record interactions
```

---

## 6. Debugging Tips

### 6.1 Responsive Layout Issues

```typescript
// Add temporary logging to useMediaQuery hook
useEffect(() => {
  console.log('Breakpoint changed:', breakpoint, {
    isMobile,
    isTablet,
    isDesktop,
    windowWidth: window.innerWidth
  });
}, [breakpoint]);
```

### 6.2 ECharts Rendering Issues

```typescript
// Check ECharts instance
const chartRef = useRef<EChartsInstance | null>(null);

useEffect(() => {
  if (chartRef.current) {
    console.log('ECharts instance:', chartRef.current);
    console.log('Chart option:', chartRef.current.getOption());
  }
}, []);
```

### 6.3 Performance Debugging

```typescript
// Add performance marks
performance.mark('chart-render-start');
// ... render chart ...
performance.mark('chart-render-end');
performance.measure('chart-render', 'chart-render-start', 'chart-render-end');

const measure = performance.getEntriesByName('chart-render')[0];
console.log('Chart render time:', measure.duration, 'ms');
```

### 6.4 Touch Gesture Debugging

```typescript
// Log touch events
useEffect(() => {
  const handleTouch = (e: TouchEvent) => {
    console.log('Touch event:', {
      type: e.type,
      touches: e.touches.length,
      targetTouches: e.targetTouches.length
    });
  };

  chartElement.addEventListener('touchstart', handleTouch);
  chartElement.addEventListener('touchmove', handleTouch);
  chartElement.addEventListener('touchend', handleTouch);

  return () => {
    chartElement.removeEventListener('touchstart', handleTouch);
    chartElement.removeEventListener('touchmove', handleTouch);
    chartElement.removeEventListener('touchend', handleTouch);
  };
}, []);
```

---

## 7. Common Issues and Solutions

### Issue 1: SSR Hydration Mismatch

**Symptom**: Warning in console about hydration mismatch

**Solution**:
```typescript
// Mark chart component as client-only
'use client';

// Or use dynamic import with ssr: false
const TimeSeriesPlot = dynamic(() => import('./TimeSeriesPlot'), {
  ssr: false
});
```

### Issue 2: Chart Not Responsive to Window Resize

**Symptom**: Chart doesn't resize when window size changes

**Solution**:
```typescript
import { useEffect } from 'react';

useEffect(() => {
  const handleResize = () => {
    chartRef.current?.resize();
  };

  window.addEventListener('resize', handleResize);
  return () => window.removeEventListener('resize', handleResize);
}, []);
```

### Issue 3: Poor Performance with Large Dataset

**Symptom**: Chart is laggy when zooming/panning

**Solution**:
```typescript
// Enable large dataset mode
series: [{
  type: 'line',
  data: largeDataset,
  large: true,              // Enable optimization
  largeThreshold: 2000,     // Trigger at 2000 points
  sampling: 'lttb'          // Use downsampling
}]
```

### Issue 4: Column Selection Not Persisting

**Symptom**: Selected columns reset when navigating episodes

**Solution**:
```typescript
// Ensure sessionStorage is being used correctly
useEffect(() => {
  const saved = sessionStorage.getItem('dataset-column-selection');
  if (saved) {
    const { selectedColumns } = JSON.parse(saved);
    setSelectedColumns(selectedColumns);
  }
}, []);

useEffect(() => {
  sessionStorage.setItem('dataset-column-selection', JSON.stringify({
    datasetPath,
    selectedColumns,
    timestamp: Date.now()
  }));
}, [selectedColumns]);
```

---

## 8. Useful Commands Reference

```bash
# Development
npm run dev                          # Start Next.js dev server
npm run dev -- --turbopack          # With Turbopack (faster)
npm run build                        # Production build
npm run start                        # Start production server

# Testing
npm run test                         # Run all tests
npm run test:watch                   # Watch mode
npm run test:coverage                # With coverage report
npm run test:e2e                     # E2E tests only

# Code Quality
npm run lint                         # ESLint check
npm run lint:fix                     # Auto-fix issues
npm run type-check                   # TypeScript check
npm run format                       # Prettier format

# Performance
npm run analyze                      # Bundle size analysis
npm run lighthouse                   # Lighthouse audit

# Database/Backend
docker-compose up                    # Start all services
docker-compose up backend            # Backend only
docker-compose logs -f backend       # View backend logs
docker-compose down                  # Stop all services
```

---

## 9. Next Steps After Quickstart

Once you've completed the quickstart and verified your local setup:

1. **Read data-model.md** - Understand TypeScript interfaces
2. **Review tasks.md** - See detailed implementation tasks (generated via `/speckit.tasks`)
3. **Start with tests** - Write component tests first (TDD approach)
4. **Implement incrementally** - Follow user story priorities (P1 → P2 → P3)
5. **Commit often** - After each completed task or logical milestone

---

## 10. Getting Help

- **Next.js 15 docs**: https://nextjs.org/docs
- **ECharts docs**: https://echarts.apache.org/en/index.html
- **TailwindCSS docs**: https://tailwindcss.com/docs
- **Project constitution**: `/home/cc/codes/code/projects/robot_data_collection/dataset_hub/.specify/memory/constitution.md`

**Questions?** Contact the team or refer to the feature spec at `specs/001-responsive-dataset-view/spec.md`.
