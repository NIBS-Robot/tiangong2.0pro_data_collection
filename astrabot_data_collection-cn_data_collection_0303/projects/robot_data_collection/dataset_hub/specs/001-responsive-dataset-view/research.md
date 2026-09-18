# Research: Responsive Dataset View with Advanced Parquet Plotting

**Feature**: 001-responsive-dataset-view
**Date**: 2025-10-23
**Status**: Completed

## Executive Summary

This research addresses two technical challenges for the dataset view/edit page:
1. **Responsive design** with auto-collapsing navigation bars for mobile/tablet devices
2. **Advanced data visualization** with zoom, pan, and data selection for large parquet datasets (up to 100k points)

**Key Decisions**:
- **Responsive Design**: Custom implementation using TailwindCSS + react-use/useMediaQuery
- **Data Visualization**: Apache ECharts (after comparing ECharts, Rerun, and Foxglove)

**Update**: After evaluating robotics-specialized visualization tools (Rerun, Foxglove) alongside general charting libraries (ECharts), **Apache ECharts** is chosen because it requires **no backend changes** (frontend-only solution), while Rerun and Foxglove both require significant backend development for data format conversion.

---

## 1. Responsive Design Approach

### Decision: Custom TailwindCSS + useMediaQuery Hook

**Rationale**:
- Next.js 15 + React 19 + TailwindCSS v4 stack is already in place
- No additional heavy dependencies needed for simple responsive layout
- TailwindCSS responsive modifiers (sm:, md:, lg:) handle most layout changes declaratively
- Custom hook for programmatic breakpoint detection when CSS alone isn't sufficient

### Implementation Strategy

**CSS-First with TailwindCSS**:
```tsx
// Mobile: hidden sidebar, overlay when toggled
// Tablet: collapsed sidebar (icons only), expandable
// Desktop: full sidebar always visible

<aside className="
  fixed md:relative
  w-full md:w-20 lg:w-72
  hidden md:block
  transition-all duration-300
">
```

**JavaScript for Dynamic Detection** (when needed):
```tsx
import { useMediaQuery } from 'react-use'; // or custom hook

const isMobile = useMediaQuery('(max-width: 767px)');
const isTablet = useMediaQuery('(min-width: 768px) and (max-width: 1023px)');
const isDesktop = useMediaQuery('(min-width: 1024px)');
```

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| **TailwindCSS only** | Zero JS, fastest, declarative | Limited for complex state logic | ✅ Primary approach |
| **react-responsive** | Full-featured, SSR support | Extra dependency (27KB) | ❌ Unnecessary |
| **Material-UI useMediaQuery** | Well-tested, SSR-aware | Requires MUI dep (too heavy) | ❌ Overkill |
| **Custom hook** | Lightweight, tailored | Need to handle SSR hydration | ✅ For edge cases |
| **react-use** | Collection of hooks, 41KB | Brings many unused hooks | ⚠️ Consider if needed |

**Final Recommendation**: Use TailwindCSS responsive classes for 90% of layout changes. Implement lightweight custom `useMediaQuery` hook (using native `window.matchMedia`) only when programmatic breakpoint detection is required for conditional logic.

### SSR Considerations (Next.js 15)

- **Server-side**: Render desktop layout by default (progressive enhancement)
- **Client-side**: Use `useEffect` to detect actual screen size and re-render if needed
- **Hydration mismatch**: Avoid by using CSS-only approach where possible

### Key Breakpoints (Industry Standard)

```typescript
export const BREAKPOINTS = {
  mobile: '(max-width: 767px)',      // <768px
  tablet: '(min-width: 768px) and (max-width: 1023px)', // 768-1023px
  desktop: '(min-width: 1024px)',    // ≥1024px
} as const;
```

### Touch Interaction Patterns

- **Mobile overlay navigation**: Slide-in from left with backdrop blur
- **Toggle button**: Hamburger icon (☰) visible on mobile/tablet
- **Gestures**: Standard tap for toggle, swipe-left to close overlay
- **Accessibility**: ARIA labels, keyboard navigation (Esc to close overlay)

---

## 2. Data Visualization Library

### Decision: Apache ECharts (Frontend-Only Solution)

**Current State**: Application uses Recharts (basic plotting without zoom/pan)
**Target State**: Apache ECharts with custom zoom, pan, data selection, and touch support

**Rationale**:

1. **No Backend Changes**: Pure frontend solution - no new API endpoints or data format conversions required
2. **Performance**: ECharts handles 100k+ data points efficiently via Canvas/WebGL rendering
3. **Built-in Zoom/Pan**: Native `dataZoom` component with multiple modes (slider, inside, touch)
4. **Touch Gestures**: Built-in pinch-to-zoom and two-finger pan for mobile devices
5. **Data Selection**: Easy to implement multi-series toggling via legend interaction
6. **Active Development**: Apache project with strong community support (2025)
7. **TypeScript Support**: Official type definitions available
8. **Smaller Bundle**: 863 KB vs 2.5+ MB for Rerun/Foxglove

### Performance Comparison

| Library | Max Data Points | Zoom/Pan | Touch Gestures | Bundle Size | Backend Changes | Performance Rating |
|---------|----------------|----------|----------------|-------------|-----------------|-------------------|
| **Apache ECharts** 🏆 | 100k+ (excellent) | ✅ Built-in | ✅ Native | 863 KB | ❌ None | ⭐⭐⭐⭐⭐ |
| **Recharts** (current) | ~10k (moderate) | ❌ None | ❌ | 445 KB | ❌ None | ⭐⭐⭐ |
| **Chart.js + zoom plugin** | ~50k (good) | ✅ Plugin | ⚠️ Limited | 245 KB | ❌ None | ⭐⭐⭐⭐ |
| **Plotly.js** | 100k+ (excellent) | ✅ Built-in | ✅ Native | 3.3 MB | ❌ None | ⭐⭐⭐⭐ |
| **D3.js** | Unlimited (custom) | ⚠️ Custom | ⚠️ Custom | 240 KB (core) | ❌ None | ⭐⭐⭐ (effort) |
| **Rerun.io** | Unlimited (columnar) | ✅ Timeline | ✅ Native | ~2.5 MB | ✅ RRD endpoint | ⭐⭐⭐⭐⭐ |
| **Foxglove** | Unlimited (MCAP) | ✅ Timeline | ✅ Native | ~3-4 MB | ✅ MCAP endpoint | ⭐⭐⭐⭐⭐ |

**Winner**: **Apache ECharts** - Best balance of performance, features, and **no backend changes required**. While Rerun/Foxglove offer superior robotics-native features, they require significant backend development effort (new data format endpoints), making them unsuitable for a frontend-focused feature.

### ECharts Key Features for Our Use Case

1. **DataZoom Component** (built-in zoom/pan):
```javascript
option = {
  dataZoom: [
    {
      type: 'inside',        // Mouse wheel + drag for zoom/pan
      xAxisIndex: 0,
      filterMode: 'none'     // Show all data, just zoom view
    },
    {
      type: 'slider',        // Visual slider for zoom range
      xAxisIndex: 0,
      bottom: 10
    }
  ]
};
```

2. **Legend Interaction** (data selection):
```javascript
legend: {
  type: 'scroll',
  data: ['Series 1', 'Series 2', ...],
  selected: { 'Series 1': true, 'Series 2': false } // Toggle series
}
```

3. **Touch Gestures** (mobile support):
```javascript
dataZoom: [{
  type: 'inside',
  zoomOnMouseWheel: true,
  moveOnMouseMove: true,
  preventDefaultMouseMove: false
}]
```

4. **Performance Optimization** (downsampling):
```javascript
series: [{
  type: 'line',
  sampling: 'lttb',  // Largest-Triangle-Three-Buckets algorithm
  large: true,       // Enable large dataset mode
  largeThreshold: 2000  // Threshold for optimization
}]
```

5. **Responsive Container**:
```tsx
<ReactECharts
  option={chartOption}
  style={{ height: '400px', width: '100%' }}
  opts={{ renderer: 'canvas' }}  // Canvas for performance
  notMerge={true}
  lazyUpdate={true}
/>
```

### Alternatives Considered

#### Robotics-Specialized Tools

**Rerun.io**:
- ✅ Perfect for multimodal robotics data
- ✅ Already integrated (`@rerun-io/web-viewer` 0.24.1)
- ✅ Native timeline sync with video playback
- ✅ Columnar API for unlimited data points
- ❌ **Requires backend RRD endpoint development** (deal-breaker)
- ❌ ~2.5 MB bundle
- **Verdict**: Excellent features, but backend requirement makes it unsuitable for frontend-only feature

**Foxglove Studio**:
- ✅ Excellent for ROS-based robotics projects
- ✅ MCAP format with 10x performance
- ✅ Native timeline sync
- ❌ **Requires backend MCAP endpoint development** (deal-breaker)
- ❌ Heavier bundle (~3-4 MB)
- ❌ ROS overhead unnecessary for non-ROS data
- **Verdict**: Too complex and requires backend changes

#### General Charting Libraries

**Apache ECharts** 🏆:
- ✅ Excellent general-purpose charting
- ✅ **No backend changes required** (frontend-only)
- ✅ Good performance (100k+ points with downsampling)
- ✅ Built-in zoom/pan with touch support
- ✅ Reasonable bundle size (863 KB)
- ✅ Active development, strong community
- ⚠️ Manual video sync needed (acceptable trade-off)
- **Verdict**: **Best fit** - powerful features without backend complexity

**Plotly.js**:
- ✅ Scientific visualizations
- ✅ 3D plots
- ❌ 3.3 MB bundle (very large)
- ❌ No robotics integration
- ❌ Slower initial load
- **Verdict**: Too heavy, no robotics features

**Stay with Recharts + Custom Zoom**:
- ✅ Already integrated, smaller bundle
- ❌ No native zoom/pan
- ❌ Poor performance with >10k points
- ❌ No timeline sync capability
- ❌ No touch gestures
- **Verdict**: Insufficient for requirements

**Chart.js with chartjs-plugin-zoom**:
- ✅ Lightweight (274 KB total)
- ✅ Good performance up to 50k points
- ❌ Limited touch gestures
- ❌ No timeline sync
- ❌ Less feature-rich
- **Verdict**: Better than Recharts, but lacks robotics features

**D3.js (custom implementation)**:
- ✅ Ultimate flexibility
- ✅ Small core bundle
- ❌ Requires significant custom code
- ❌ Timeline sync would be fully custom
- ❌ Steeper learning curve
- **Verdict**: Too much effort for achievable gains

### Migration Strategy (Recharts → ECharts)

**Current Component**: `TimeSeriesPlot.tsx` (Recharts-based)
**Target Component**: `TimeSeriesPlot.tsx` (ECharts-based)

**Migration Steps**:
1. Install dependencies: `echarts` (863 KB), `echarts-for-react` (React wrapper)
2. Keep same component interface (`TimeSeriesPlotProps`)
3. Transform data format: Recharts array → ECharts series objects
4. Implement dataZoom, legend, tooltip, toolbox
5. Add downsampling for >10k points
6. Test with existing parquet data

**Backward Compatibility**: Maintain same props interface, internal implementation swap only.

**Key Advantage**: Drop-in replacement for Recharts with advanced features, no backend changes needed.

### Integration with Current App

**Current Flow**:
```
ParquetDataVisualization → TimeSeriesPlot (Recharts)
```

**Updated Flow**:
```
ParquetDataVisualization → TimeSeriesPlot (ECharts)
  ↓
  Manages: column selection state
  ↓
TimeSeriesPlot renders ECharts with:
  - dataZoom for zoom/pan
  - legend for series selection
  - tooltip for hover values
  - responsive container
```

**No Backend Changes**: Uses existing parquet data APIs

**Session Storage for Preferences**:
```typescript
// Persist user's selected columns across episodes
sessionStorage.setItem('selected-columns', JSON.stringify(selectedColumns));
```

---

## 3. Technical Context

Based on research and current codebase review:

**Language/Version**: TypeScript 5.x, JavaScript ES2022
**Primary Dependencies**:
- Next.js 15.5.2 (React 19.1.0)
- TailwindCSS v4 (already configured)
- Apache ECharts 5.5+ (to be added)
- echarts-for-react 3.x (React wrapper)
- framer-motion 12.x (existing, for animations)
- @headlessui/react 2.x (existing, for overlay/dialog)

**Storage**: Browser sessionStorage for column selection persistence
**Testing**: Component tests (Vitest/Jest), E2E tests (Playwright) for responsive breakpoints
**Target Platform**: Modern browsers (Chrome 120+, Firefox 120+, Safari 17+, Edge 120+)
**Project Type**: Web application (Next.js fullstack)
**Performance Goals**: <500ms plot rendering for 100k points, <100ms layout shift on resize
**Constraints**: Bundle size impact <1MB additional, mobile-first approach
**Scale/Scope**: Single dataset view page, 20-50 data columns typical, up to 100k+ data points per series

---

## 4. Detailed Analysis: Rerun vs Foxglove vs ECharts

### 4.1 Feature Matrix

| Feature | Rerun.io | Foxglove | Apache ECharts |
|---------|----------|----------|----------------|
| **Timeline Sync** | ✅ Native, automatic | ✅ Native, automatic | ❌ Manual custom code |
| **Video Playback** | ✅ Built-in | ✅ Built-in | ❌ Separate component |
| **Time-Series Plots** | ✅ Built-in | ✅ Built-in | ✅ Primary purpose |
| **Zoom/Pan** | ✅ Timeline-based | ✅ Timeline-based | ✅ Chart-based only |
| **Touch Gestures** | ✅ Native | ✅ Native | ✅ Native (charts only) |
| **Data Streaming** | ✅ Columnar RRD | ✅ MCAP format | ❌ Load all data |
| **Mobile Responsive** | ✅ Adaptive UI | ✅ Adaptive UI | ⚠️ Manual responsive |
| **Column Selection** | ✅ Blueprint config | ✅ Panel config | ⚠️ Manual implementation |
| **Already Integrated** | ✅ Yes (v0.24.1) | ❌ No | ❌ No |
| **Backend Changes** | ⚠️ RRD endpoint | ⚠️ MCAP endpoint | ❌ None (frontend-only) |
| **Bundle Size** | ~2.5 MB | ~3-4 MB | ~863 KB (chart only) |
| **WebGL Requirement** | ✅ Yes | ✅ Yes (optional) | ❌ No |
| **React Component** | ✅ Official | ✅ Embeddable | ✅ Wrapper available |
| **TypeScript Support** | ✅ Types included | ✅ TS codebase | ✅ Official types |
| **Learning Curve** | Low (docs excellent) | Medium (ROS knowledge helpful) | Medium (chart configs) |

### 4.2 Pros/Cons Summary

#### Rerun.io 🏆

**Pros**:
1. **Already installed** - Zero new frontend dependencies
2. **Unified solution** - Consolidates video + plots + timeline into single viewer
3. **Automatic sync** - No manual frame synchronization code needed
4. **Robotics-native** - Purpose-built for multimodal sensor data
5. **Column-oriented performance** - Handles unlimited data points efficiently
6. **Blueprint configuration** - Programmatic layout control
7. **Simple embedding** - Single React component replaces multiple components

**Cons**:
1. **Backend changes required** - Need new endpoint to generate RRD format
2. **WebGL requirement** - May not work on older devices (rare in 2025)
3. **~2.5 MB bundle** - Larger than chart-only solution, but replaces multiple components
4. **Version coupling** - SDK version must match viewer version (manageable)

**Decision Weight**: **9/10** - Strongest fit for robotics dataset viewer

#### Foxglove

**Pros**:
1. **ROS-native** - Excellent if using ROS middleware
2. **MCAP format** - 10x performance for large bag files
3. **Custom panels** - Extensible with React plugins
4. **Production-grade** - Used by major robotics companies

**Cons**:
1. **Not integrated** - Would be entirely new dependency (~3-4 MB)
2. **ROS overhead** - More complex than needed for non-ROS data
3. **Larger bundle** - Bigger than Rerun without clear advantages for this use case
4. **Backend complexity** - Would need MCAP conversion endpoint

**Decision Weight**: **7/10** - Excellent tool, but overkill for non-ROS application

#### Apache ECharts

**Pros**:
1. **Chart-only focus** - Smaller bundle for plotting alone
2. **No backend changes** - Frontend-only solution
3. **Mature library** - Well-documented, stable
4. **Flexible customization** - Full control over chart appearance

**Cons**:
1. **No timeline sync** - Would need custom code to sync with video
2. **No video support** - Still need separate video components
3. **Manual column selection** - Need to build UI and state management
4. **New dependency** - +863 KB, plus effort to integrate
5. **Not robotics-aware** - General-purpose, no domain-specific features

**Decision Weight**: **6/10** - Good for charts, but missing critical features

### 4.3 Total Cost of Ownership

| Aspect | Rerun.io | Foxglove | ECharts |
|--------|----------|----------|---------|
| **Initial Development** | Low (already integrated) | High (new integration) | Medium (chart migration) |
| **Backend Work** | Medium (RRD endpoint) | Medium (MCAP endpoint) | None |
| **Frontend Work** | Low (single component) | Medium (embed + config) | High (custom sync) |
| **Maintenance** | Low (unified solution) | Medium (custom panels) | High (manual sync maintenance) |
| **Bundle Impact** | +2.5 MB (but -video -timeline -plot components) | +3-4 MB | +863 KB (chart only, still need video/timeline) |
| **Performance** | Excellent (streaming) | Excellent (MCAP) | Good (limited to loaded data) |
| **User Experience** | Excellent (native timeline) | Excellent (native timeline) | Good (charts only) |

**Winner**: **Rerun.io** - Lowest TCO due to existing integration and unified approach

### 4.4 Risk Assessment

| Risk | Rerun.io | Foxglove | ECharts |
|------|----------|----------|---------|
| **Breaking Changes** | Low (stable API) | Low (stable) | Low (stable) |
| **Performance Issues** | Low (streaming design) | Low (optimized) | Medium (large datasets) |
| **Browser Compatibility** | Medium (WebGL) | Low (graceful fallback) | Low (Canvas/SVG) |
| **Learning Curve** | Low (simple API) | Medium (ROS concepts) | Medium (config complexity) |
| **Vendor Lock-in** | Low (open source) | Low (open source) | Low (Apache license) |
| **Integration Complexity** | Low (already used) | High (new system) | Medium (custom sync) |

### 4.5 Final Recommendation

**Choose Apache ECharts** for the following reasons:

1. **No Backend Changes** - Frontend-only solution, no new API endpoints or data conversions required
2. **Performance** - Handles 100k+ data points with LTTB downsampling and Canvas rendering
3. **Feature-Rich** - Built-in zoom/pan, touch gestures, legend interaction, responsive design
4. **Proven Technology** - Apache project with excellent documentation and community support
5. **Reasonable Bundle** - 863 KB is acceptable for the advanced features provided
6. **TypeScript Support** - Official type definitions ensure type-safe development

**Trade-off Accepted**: Manual video-plot synchronization remains (existing complexity) versus backend development effort required by Rerun/Foxglove:
- Rerun/Foxglove offer superior robotics-native features
- BUT require ~2-5 days backend development for RRD/MCAP endpoints
- For a **frontend-focused feature** enhancement, avoiding backend changes is the right priority
- Video sync can be improved incrementally without blocking this feature

---

## 5. Key Implementation Considerations

### Responsive Design

1. **Layout State Management**:
   - Use React state for sidebar collapsed/expanded
   - Persist user preference in localStorage (optional)
   - Sync with CSS breakpoints

2. **Performance**:
   - Avoid re-renders on window resize (debounce)
   - Use CSS transforms for sidebar animations (GPU-accelerated)
   - Lazy-load mobile overlay content

3. **Accessibility**:
   - Focus trap in mobile overlay
   - Keyboard shortcuts (Esc to close)
   - ARIA attributes for screen readers

### Data Visualization

1. **Data Loading**:
   - Stream parquet data from backend (already implemented)
   - Transform to ECharts format in useEffect
   - Show loading skeleton during data fetch

2. **Performance Optimization**:
   - Enable ECharts `large` mode for >2k points
   - Use LTTB downsampling algorithm
   - Debounce zoom/pan events (300ms)
   - Virtualize legend if >50 columns

3. **User Experience**:
   - Persistent zoom state when switching series
   - Reset zoom button always visible
   - Touch-friendly controls (larger hit targets)
   - Responsive tooltip positioning

4. **Data Selection UI**:
   - Checkbox list in collapsible panel
   - Search/filter for >20 columns
   - "Select All" / "Deselect All" buttons
   - Visual preview of selected series count

---

## 6. Risks and Mitigation

| Risk | Impact | Mitigation |
|------|--------|------------|
| ECharts bundle size (+863KB) | High | Code splitting, lazy load chart component |
| Performance degradation with 100k+ points | High | Implement downsampling, test with real data |
| Touch gesture conflicts on mobile | Medium | Configure event delegation carefully |
| SSR hydration mismatch | Medium | Use client-only rendering for chart |
| Learning curve for ECharts API | Low | Use official docs, code examples |

---

## 7. References

### Responsive Design
- [Next.js + TailwindCSS Responsive Sidebar Patterns](https://reacthustle.com/blog/nextjs-react-responsive-collapsible-sidebar-tailwind)
- [TailwindCSS Responsive Design Documentation](https://tailwindcss.com/docs/responsive-design)
- [react-use useMediaQuery Hook](https://github.com/streamich/react-use)
- [Material-UI useMediaQuery (SSR patterns)](https://mui.com/material-ui/react-use-media-query/)

### Data Visualization (ECharts - Chosen Solution)
- [Apache ECharts Official Documentation](https://echarts.apache.org/en/index.html)
- [ECharts Data Zoom Component](https://echarts.apache.org/en/option.html#dataZoom)
- [echarts-for-react (React wrapper)](https://github.com/hustcc/echarts-for-react)
- [LTTB Downsampling Algorithm](https://github.com/sveinn-steinarsson/flot-downsample)
- [ECharts Large Dataset Optimization](https://echarts.apache.org/handbook/en/best-practices/canvas-vs-svg/)

### Robotics Visualization Tools (Evaluated but not chosen - require backend changes)
- [Rerun Official Documentation](https://rerun.io/docs)
- [Rerun Feature Showcase: Plots](https://rerun.io/examples/feature-showcase/plots)
- [Foxglove Official Site](https://foxglove.dev/)
- [Comparing Robotics Visualization Tools: RViz, Foxglove, Rerun](https://www.reduct.store/blog/comparison-rviz-foxglove-rerun)
- [RViz vs Foxglove vs Rerun (2025): Practical Guide](https://foxglove.dev/robotics/rviz-vs-foxglove-vs-rerun)

### General Chart Libraries Comparison
- [Best React Chart Libraries 2025 Comparison](https://blog.logrocket.com/best-react-chart-libraries-2025/)
- [Comparing React Charting Libraries - Performance Analysis](https://medium.com/@ponshriharini/comparing-8-popular-react-charting-libraries-performance-features-and-use-cases-cc178d80b3ba)

### Performance Optimization
- [React Performance Optimization with useSyncExternalStore](https://medium.com/@grama.marcel01/boosting-react-performance-how-i-optimized-usemediaquery-with-usesyncexternalstore-b5450e54e7a2)

---

## 8. Next Steps

1. **Phase 1 Design**:
   - Create data model for plot viewport state
   - Define API contracts (no backend changes - use existing APIs)
   - Write quickstart guide for ECharts local testing

2. **Implementation** (/speckit.tasks):
   - Install Apache ECharts dependencies (`echarts`, `echarts-for-react`)
   - Implement responsive layout with TailwindCSS
   - Migrate TimeSeriesPlot component to ECharts
   - Add column selection UI
   - Implement zoom/pan/touch controls
   - Write component tests

3. **Testing**:
   - Test on real mobile devices (iOS Safari, Android Chrome)
   - Performance profiling with Chrome DevTools
   - Accessibility audit (WCAG 2.1 AA compliance)
   - Load testing with 100k+ data point datasets

---

## Summary

**Final Decision**: Upgrade to **Apache ECharts** for advanced parquet data plotting with the following key advantages:

1. ✅ **No backend changes** - Frontend-only solution, leverages existing parquet data APIs
2. ✅ **Performance** - Handles 100k+ data points with LTTB downsampling and Canvas rendering
3. ✅ **Feature-rich** - Built-in zoom/pan, touch gestures, legend interaction, responsive design
4. ✅ **Proven technology** - Apache project with excellent documentation and active community
5. ✅ **Reasonable bundle** - 863 KB is acceptable for the advanced features provided
6. ⚠️ **Trade-off** - Manual video-plot sync remains (existing complexity), but avoids 2-5 days backend development

**Why not Rerun/Foxglove?** While these robotics-specialized tools offer superior native features (timeline sync, multimodal data), they **require significant backend development** for RRD/MCAP format conversion endpoints. For a **frontend-focused feature**, ECharts provides the best balance of features and implementation simplicity.
