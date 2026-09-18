# Refactoring Tasks: UI Improvements

**Feature**: 001-responsive-dataset-view
**Type**: Refactoring
**Created**: 2025-10-23
**Total Tasks**: 13

## Task Breakdown

### Phase 1: Sidebar Layout Fix (R001-R003)

**Priority**: Critical
**Estimated Time**: 2-3 hours
**Dependencies**: None

---

#### R001 - Fix sidebar z-index hierarchy

**Description**: Update ResponsiveSidebar z-index to be below topbar and ensure mobile overlay has correct z-index

**Files to Modify**:
- `frontend/src/components/layout/ResponsiveSidebar.tsx`
- `frontend/tailwind.config.ts` (if z-index custom values needed)

**Implementation Steps**:
1. Identify current z-index values for sidebar and topbar
2. Define z-index hierarchy in Tailwind config or CSS variables
3. Update ResponsiveSidebar z-index to be lower than topbar
4. Update MobileNavOverlay z-index to be above content but below topbar
5. Test at all breakpoints (mobile, tablet, desktop)

**Test Cases**:
- [ ] Sidebar doesn't overlap topbar on desktop
- [ ] Mobile overlay doesn't overlap topbar
- [ ] Collapsed sidebar toggle button is accessible
- [ ] Z-index hierarchy: topbar > mobile overlay > content > sidebar

**Acceptance Criteria**:
- ✅ No visual overlap between sidebar and topbar
- ✅ Z-index values documented in code comments
- ✅ All responsive tests pass

---

#### R002 - Implement complete hide on collapse

**Description**: Change collapse behavior from width animation to visibility toggle, completely hiding sidebar when collapsed

**Files to Modify**:
- `frontend/src/components/layout/ResponsiveSidebar.tsx`
- `frontend/src/hooks/useResponsiveLayout.ts` (if state logic needs update)

**Implementation Steps**:
1. Change from CSS width transition to conditional rendering
2. Add smooth opacity transition on show/hide
3. Update collapse state to trigger unmount instead of width:0
4. Remove DOM rendering when `isSidebarCollapsed === true`
5. Ensure toggle button remains accessible when sidebar hidden

**Test Cases**:
- [ ] Sidebar DOM elements not present when collapsed
- [ ] Smooth fade in/out transition
- [ ] No white space where sidebar was
- [ ] Toggle button shows/hides sidebar correctly

**Acceptance Criteria**:
- ✅ Sidebar completely removed from DOM when collapsed
- ✅ Smooth transitions without visual glitches
- ✅ Memory freed when sidebar unmounted

---

#### R003 - Update layout grid to accommodate sidebar changes

**Description**: Adjust main content grid when sidebar is hidden to use full width

**Files to Modify**:
- `frontend/src/app/dataset/[...path]/page.tsx` (if layout wrapper)
- `frontend/src/components/ParquetDataVisualization.tsx` (main content area)

**Implementation Steps**:
1. Identify grid container that splits sidebar and content
2. Update grid columns based on sidebar visibility state
3. Add CSS Grid auto-flow to fill available space
4. Test responsive behavior on window resize
5. Ensure smooth width transitions

**Test Cases**:
- [ ] Content uses full width when sidebar hidden
- [ ] Content adjusts width when sidebar shown
- [ ] No layout shift or jump during transition
- [ ] Works at all breakpoints

**Acceptance Criteria**:
- ✅ Content expands to fill space when sidebar hidden
- ✅ Smooth width transitions
- ✅ No horizontal scrollbar appears

---

### Phase 2: Remove Table View (R004-R006)

**Priority**: High
**Estimated Time**: 1-2 hours
**Dependencies**: None

---

#### R004 - Remove table view mode toggle

**Description**: Delete viewMode state and toggle buttons from UI

**Files to Modify**:
- `frontend/src/components/ParquetDataVisualization.tsx`

**Implementation Steps**:
1. Remove `viewMode` state variable
2. Remove "Table" / "Plot" toggle button JSX
3. Remove `setViewMode` setter
4. Clean up unused imports (if any button components)

**Test Cases**:
- [ ] No table/plot toggle visible in UI
- [ ] Component still renders plot view
- [ ] No console errors from missing state

**Acceptance Criteria**:
- ✅ Toggle buttons removed from UI
- ✅ State variables cleaned up
- ✅ No broken references

---

#### R005 - Remove table rendering logic

**Description**: Delete renderDataTable function and table-related components

**Files to Modify**:
- `frontend/src/components/ParquetDataVisualization.tsx`

**Implementation Steps**:
1. Delete `renderDataTable()` function
2. Remove conditional rendering `{viewMode === 'table' ? ... : ...}`
3. Remove table-specific data transformation code
4. Clean up table-related utility functions

**Test Cases**:
- [ ] No table rendering code in component
- [ ] Plot view renders correctly
- [ ] Data transformation works for plot

**Acceptance Criteria**:
- ✅ All table code removed
- ✅ Only plot rendering remains
- ✅ Component size reduced

---

#### R006 - Simplify component state

**Description**: Remove table-related state variables and update tests

**Files to Modify**:
- `frontend/src/components/ParquetDataVisualization.tsx`
- `frontend/tests/components/ParquetDataVisualization.test.tsx` (if exists)

**Implementation Steps**:
1. Remove any table-specific state (pagination, sorting, etc.)
2. Update component to only handle plot state
3. Remove table view test cases
4. Update snapshot tests if applicable

**Test Cases**:
- [ ] No unused state variables
- [ ] All tests pass
- [ ] No table-related test cases remain

**Acceptance Criteria**:
- ✅ Component simplified
- ✅ Tests updated and passing
- ✅ No dead code

---

### Phase 3: Plot Layout Refactor (R007-R009)

**Priority**: High
**Estimated Time**: 3-4 hours
**Dependencies**: None

---

#### R007 - Redesign plot container layout

**Description**: Improve plot container structure to prevent overlap between controls and chart

**Files to Modify**:
- `frontend/src/components/ParquetDataVisualization.tsx`

**Implementation Steps**:
1. Restructure container from flex to CSS Grid
2. Define grid areas: `[column-selector] [plot-header] [plot-controls] [chart-area]`
3. Set appropriate row heights: auto for header/controls, 1fr for chart
4. Add gap between grid areas
5. Ensure column selector has fixed width (e.g., 320px)

**Grid Layout**:
```css
grid-template-areas:
  "selector header"
  "selector controls"
  "selector chart";
grid-template-columns: 320px 1fr;
grid-template-rows: auto auto 1fr;
gap: 1rem;
```

**Test Cases**:
- [ ] Column selector on left (320px wide)
- [ ] Plot header and controls on right
- [ ] Chart area takes remaining height
- [ ] No overlap at any viewport size

**Acceptance Criteria**:
- ✅ Clean grid layout with proper spacing
- ✅ No visual overlap
- ✅ Responsive behavior maintained

---

#### R008 - Separate plot controls from chart

**Description**: Extract plot title and controls into dedicated section above chart

**Files to Modify**:
- `frontend/src/components/ParquetDataVisualization.tsx`

**Implementation Steps**:
1. Create separate `<div>` for plot title
2. Create separate `<div>` for plot controls (Generate button, etc.)
3. Place both above the chart component
4. Add padding/margins between sections
5. Use flexbox for control button layout

**Structure**:
```tsx
<div className="plot-container grid ...">
  <div className="column-selector">...</div>
  <div className="plot-header">
    <h3>Data Visualization</h3>
  </div>
  <div className="plot-controls">
    <button>Generate Plot</button>
    <button>Reset</button>
  </div>
  <div className="chart-area">
    <TimeSeriesPlot ... />
  </div>
</div>
```

**Test Cases**:
- [ ] Plot title visible and not overlapping
- [ ] Controls visible and clickable
- [ ] Chart area clearly separated
- [ ] Spacing consistent across breakpoints

**Acceptance Criteria**:
- ✅ Clear visual hierarchy
- ✅ No control/chart overlap
- ✅ Adequate padding/margins

---

#### R009 - Make plot title and controls responsive

**Description**: Ensure plot controls stack properly on mobile and adjust for small screens

**Files to Modify**:
- `frontend/src/components/ParquetDataVisualization.tsx`

**Implementation Steps**:
1. Use flexbox with flex-wrap for control buttons
2. Add responsive breakpoints for stacking (< 768px)
3. Adjust button sizes for mobile (full-width or larger tap targets)
4. Test at 320px, 768px, 1024px, 1920px widths
5. Ensure plot title font size scales responsively

**Responsive Classes**:
```tsx
<div className="flex flex-wrap gap-2 md:flex-nowrap">
  <button className="flex-1 md:flex-initial">Generate Plot</button>
  <button className="flex-1 md:flex-initial">Reset</button>
</div>
```

**Test Cases**:
- [ ] Controls stack vertically on mobile (< 768px)
- [ ] Controls horizontal on tablet/desktop (≥ 768px)
- [ ] Buttons have adequate tap targets (min 44x44px)
- [ ] Title font size readable at all sizes

**Acceptance Criteria**:
- ✅ Responsive layout at all breakpoints
- ✅ Good mobile UX
- ✅ No horizontal scrolling

---

### Phase 4: Fine-Grained Dimension Selection (R010-R013)

**Priority**: Medium
**Estimated Time**: 4-6 hours
**Dependencies**: R007-R009 (layout must be in place)

---

#### R010 - Analyze parquet column structure

**Description**: Identify multi-dimensional columns and determine dimension count

**Files to Modify**:
- `frontend/src/hooks/useParquetData.ts` (add dimension analysis)
- `frontend/src/types/charts.ts` (add dimension metadata)

**Implementation Steps**:
1. Inspect parquet schema metadata
2. Identify columns with array/vector types
3. Extract dimension count for each multi-dimensional column
4. Create helper function `getColumnDimensions(columnName: string): number | null`
5. Update ColumnInfo interface to include `dimensionCount?: number`

**Data Structure**:
```typescript
interface ColumnInfo {
  name: string;
  displayName: string;
  type: 'numeric' | 'other';
  category?: string;
  dimensionCount?: number; // e.g., 6 for 6D joint positions
}
```

**Test Cases**:
- [ ] Multi-dimensional columns identified correctly
- [ ] Dimension count extracted accurately
- [ ] Single-dimensional columns return null or 1
- [ ] Edge cases handled (empty columns, non-numeric)

**Acceptance Criteria**:
- ✅ Dimension metadata available for all columns
- ✅ Helper function works correctly
- ✅ Type definitions updated

---

#### R011 - Create DimensionSelector component

**Description**: Build UI component for selecting individual dimensions within a column

**Files to Create**:
- `frontend/src/components/ui/DimensionSelector.tsx`
- `frontend/tests/components/DimensionSelector.test.tsx`

**Component Props**:
```typescript
interface DimensionSelectorProps {
  column: string;
  dimensionCount: number;
  selectedDimensions: number[] | 'all';
  onDimensionChange: (column: string, dims: number[] | 'all') => void;
}
```

**Component UI**:
```tsx
<div className="dimension-selector">
  <label>Dimensions:</label>
  <div className="dimension-checkboxes">
    <label>
      <input type="checkbox" checked={all} onChange={toggleAll} />
      All
    </label>
    {Array.from({ length: dimensionCount }).map((_, i) => (
      <label key={i}>
        <input type="checkbox" checked={selected.includes(i)} onChange={() => toggle(i)} />
        {i}
      </label>
    ))}
  </div>
</div>
```

**Test Cases**:
- [ ] Renders correct number of dimension checkboxes
- [ ] "All" checkbox selects/deselects all dimensions
- [ ] Individual dimensions can be toggled
- [ ] onChange callback fires with correct data
- [ ] Component hidden when dimensionCount is 1

**Acceptance Criteria**:
- ✅ Component renders correctly
- ✅ All interactions work
- ✅ Tests pass

---

#### R012 - Integrate dimension selection with plot

**Description**: Update plot data transformation to filter by selected dimensions

**Files to Modify**:
- `frontend/src/components/ParquetDataVisualization.tsx`
- `frontend/src/components/TimeSeriesPlot.tsx` (if series naming changes)

**Implementation Steps**:
1. Add dimension selection state: `columnDimensions: { [column: string]: number[] | 'all' }`
2. Update data transformation to expand multi-dimensional columns
3. Filter data series based on selected dimensions
4. Update legend labels to show "column[dim]" format (e.g., "joint_positions[0]")
5. Default behavior: when column selected, all dimensions selected

**Data Transformation Example**:
```typescript
// Before: plot column "joint_positions" as single series
// After: plot "joint_positions[0]", "joint_positions[1]", ..., "joint_positions[5]"

const expandedSeries = selectedColumns.flatMap(col => {
  const dims = columnDimensions[col] || 'all';
  const dimCount = getColumnDimensions(col);

  if (dims === 'all' && dimCount > 1) {
    return Array.from({ length: dimCount }, (_, i) => ({
      name: `${col}[${i}]`,
      data: extractDimension(col, i)
    }));
  } else if (Array.isArray(dims)) {
    return dims.map(i => ({
      name: `${col}[${i}]`,
      data: extractDimension(col, i)
    }));
  } else {
    return [{ name: col, data: extractColumn(col) }];
  }
});
```

**Test Cases**:
- [ ] Multi-dimensional columns expanded correctly
- [ ] Dimension filtering works
- [ ] Legend shows "column[dim]" format
- [ ] Default "all" behavior works
- [ ] Single-dimensional columns unchanged

**Acceptance Criteria**:
- ✅ Plot shows only selected dimensions
- ✅ Legend labels clear and descriptive
- ✅ Default behavior intuitive

---

#### R013 - Add dimension selection UI

**Description**: Place DimensionSelector on right side of column list, show only when applicable

**Files to Modify**:
- `frontend/src/components/ui/DataColumnSelector.tsx` (or ParquetDataVisualization)

**Implementation Steps**:
1. Add DimensionSelector next to column list
2. Show/hide based on:
   - Column is selected
   - Column has dimensionCount > 1
3. Position on right side of column checkboxes
4. Wire up onDimensionChange callback
5. Update layout to accommodate dimension selector

**Layout Structure**:
```tsx
<div className="flex gap-4">
  <DataColumnSelector
    columns={columns}
    selectedColumns={selectedColumns}
    onSelectionChange={setSelectedColumns}
  />
  {selectedColumns.length > 0 && (
    <div className="dimension-selectors">
      {selectedColumns
        .filter(col => getColumnDimensions(col) > 1)
        .map(col => (
          <DimensionSelector
            key={col}
            column={col}
            dimensionCount={getColumnDimensions(col)}
            selectedDimensions={columnDimensions[col] || 'all'}
            onDimensionChange={handleDimensionChange}
          />
        ))
      }
    </div>
  )}
</div>
```

**Test Cases**:
- [ ] Dimension selector appears when multi-dim column selected
- [ ] Dimension selector hidden when column deselected
- [ ] Multiple dimension selectors shown for multiple columns
- [ ] Layout doesn't break with many selectors
- [ ] Responsive behavior maintained

**Acceptance Criteria**:
- ✅ Dimension selector integrated into UI
- ✅ Shows/hides correctly
- ✅ Layout clean and organized

---

## Test Coverage

### Unit Tests to Create/Update

1. **DimensionSelector.test.tsx** (new)
   - Dimension checkbox rendering
   - "All" checkbox functionality
   - Individual dimension toggling
   - onChange callback

2. **useDimensionSelection.test.ts** (new)
   - State management
   - Default "all" behavior
   - Dimension filtering logic

3. **ResponsiveSidebar.test.tsx** (update)
   - Conditional rendering tests
   - Z-index verification

4. **ParquetDataVisualization.test.tsx** (update)
   - Remove table view tests
   - Add dimension selection tests
   - Add layout structure tests

5. **DataColumnSelector.test.tsx** (update)
   - Integration with dimension selector

### Integration Tests

- [ ] Full workflow: select column → see dimension selector → select dimensions → plot updates
- [ ] Responsive behavior at all breakpoints
- [ ] Sidebar collapse/expand with no overlaps

### Manual Testing Checklist

- [ ] Sidebar z-index correct at all breakpoints
- [ ] Sidebar completely hidden when collapsed
- [ ] No table view toggle in UI
- [ ] Plot controls don't overlap chart
- [ ] Dimension selector appears for multi-dim columns
- [ ] Dimension selection defaults to "all"
- [ ] Plot shows only selected dimensions
- [ ] Legend shows "column[dim]" format
- [ ] Layout responsive at 320px, 768px, 1024px, 1920px

## Dependencies and Execution Order

```
Phase 1 (R001-R003): Can execute in parallel
Phase 2 (R004-R006): Can execute in parallel
Phase 3 (R007-R009): Sequential (R007 → R008 → R009)
Phase 4 (R010-R013): Sequential (R010 → R011 → R012 → R013)
                     Depends on: Phase 3 complete
```

## Success Metrics

- ✅ All 13 tasks completed
- ✅ All unit tests passing
- ✅ All integration tests passing
- ✅ Manual testing checklist complete
- ✅ No regressions in existing features
- ✅ Performance maintained (no slow down)
- ✅ Accessibility maintained (WCAG 2.1 AA)

---

**Total Estimated Time**: 10-15 hours
**Recommended Execution**: Sequential by phase
**Risk Level**: Medium (UI refactoring always has layout risks)
