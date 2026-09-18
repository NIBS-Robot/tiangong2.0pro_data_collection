# Refactoring Plan: UI Improvements for Responsive Dataset View

**Created**: 2025-10-23
**Feature**: 001-responsive-dataset-view
**Type**: Refactoring
**Priority**: High

## Overview

This refactoring addresses critical UI/UX issues identified during implementation and testing, improving the collapsible sidebar behavior and data visualization controls.

## User Requirements

### 1. Sidebar Improvements
**Issue**: Collapsible sidebar overlaps with topbar when toggled
**Requirements**:
- Fix z-index layering so sidebar doesn't overlap topbar
- Completely hide the sidebar when collapsed (not just collapse width)
- Ensure smooth transitions without visual glitches

### 2. Data Visualization Refactoring
**Issue**: Plot controls and labels overlap, table view is redundant
**Requirements**:
- **(a)** Remove table view and view selection logic entirely
- **(b)** Reformat plot layout to prevent label/control overlap
- **(c)** Add fine-grained dimension selection (default: all dimensions plotted)

## Technical Analysis

### Current Implementation Issues

#### Issue 1: Sidebar Z-Index Conflict
**Location**: `frontend/src/components/layout/ResponsiveSidebar.tsx`
**Problem**:
- Sidebar uses fixed/absolute positioning
- Z-index not properly coordinated with topbar
- Collapsed state still renders sidebar DOM elements

**Current Code Structure**:
```tsx
// ResponsiveSidebar renders with fixed positioning
// On collapse, width changes but element remains visible
```

#### Issue 2: Table View Redundancy
**Location**: `frontend/src/components/ParquetDataVisualization.tsx`
**Problem**:
- Both table and plot views exist
- View toggle adds unnecessary complexity
- Table view not frequently used for time-series data

**Current Code**:
```tsx
const [viewMode, setViewMode] = useState<'plot' | 'table'>('plot');
// Conditional rendering based on viewMode
```

#### Issue 3: Plot Control Overlap
**Location**: `frontend/src/components/ParquetDataVisualization.tsx`
**Problem**:
- Plot title, controls, and chart render in same container
- Insufficient spacing causes overlap at certain viewport sizes
- Column selector takes up horizontal space needed for plot

**Current Layout**:
```
[Column Selector (left)] [Plot Title + Controls + Chart (right)]
```

#### Issue 4: Missing Fine-Grained Dimension Selection
**Current**: Only column-level selection exists
**Needed**: Per-dimension selection within multi-dimensional columns
**Example**:
- Column: `joint_positions` (6D array)
- Should allow selecting: dimension 0, 1, 2, 3, 4, 5 individually
- Default: plot all dimensions

## Refactoring Tasks

### Task Group 1: Sidebar Layout Fix

**R001** - Fix sidebar z-index hierarchy
- Update ResponsiveSidebar z-index to be below topbar
- Ensure mobile overlay has correct z-index
- Test across breakpoints (mobile, tablet, desktop)

**R002** - Implement complete hide on collapse
- Change collapse behavior from width animation to visibility toggle
- Remove DOM rendering when sidebar is collapsed
- Add CSS transitions for smooth show/hide

**R003** - Update layout grid to accommodate sidebar changes
- Adjust main content grid when sidebar is hidden
- Ensure no white space where sidebar was
- Test responsive behavior on window resize

### Task Group 2: Remove Table View

**R004** - Remove table view mode toggle
- Delete viewMode state and setter
- Remove "Table" / "Plot" toggle buttons
- Clean up unused imports

**R005** - Remove table rendering logic
- Delete renderDataTable function
- Remove table-related components/utilities
- Clean up data transformation for table view

**R006** - Simplify component state
- Remove table-related state variables
- Update component to only handle plot view
- Update tests to remove table view test cases

### Task Group 3: Reformat Plot Layout

**R007** - Redesign plot container layout
- Change from horizontal split to vertical stacking
- Structure: [Column Selector Top] [Plot Controls] [Chart Area]
- Use CSS Grid for consistent spacing

**R008** - Separate plot controls from chart
- Extract plot title and controls into dedicated section
- Add padding/margins to prevent overlap
- Ensure controls don't overlay chart at any viewport size

**R009** - Make plot title and controls responsive
- Stack controls vertically on mobile
- Use flexbox for button groups
- Test at 320px, 768px, 1024px, 1920px widths

### Task Group 4: Fine-Grained Dimension Selection

**R010** - Analyze parquet column structure
- Identify multi-dimensional columns in dataset
- Determine dimension count per column
- Create data model for dimension metadata

**R011** - Create DimensionSelector component
```tsx
interface DimensionSelectorProps {
  column: string;
  dimensions: number; // e.g., 6 for 6D array
  selectedDimensions: number[]; // e.g., [0, 1, 2]
  onDimensionChange: (column: string, dims: number[]) => void;
}
```

**R012** - Integrate dimension selection with plot
- Update plot data transformation to filter by dimensions
- Modify legend to show "column_name[dim]" format
- Default behavior: select all dimensions

**R013** - Add dimension selection UI
- Place selector on right side of column list
- Show only when multi-dimensional column selected
- Use checkboxes or multi-select dropdown
- Example UI:
```
[Column List]        [Dimension Selector]
☑ joint_positions    Dimensions: ☑0 ☑1 ☑2 ☑3 ☑4 ☑5
☐ velocities         (hidden - not selected)
☐ forces            (hidden - not selected)
```

## Implementation Strategy

### Phase 1: Sidebar Fixes (R001-R003)
**Priority**: Critical - affects all pages
**Estimated Time**: 2-3 hours
**Risks**: May require testing across multiple screen sizes
**Dependencies**: None

### Phase 2: Remove Table View (R004-R006)
**Priority**: High - simplifies codebase
**Estimated Time**: 1-2 hours
**Risks**: Low - purely removing code
**Dependencies**: None

### Phase 3: Plot Layout Refactor (R007-R009)
**Priority**: High - fixes overlap issues
**Estimated Time**: 3-4 hours
**Risks**: May affect existing responsive behavior
**Dependencies**: None

### Phase 4: Dimension Selection (R010-R013)
**Priority**: Medium - new feature
**Estimated Time**: 4-6 hours
**Risks**: Requires understanding parquet schema, may be complex
**Dependencies**: R007-R009 (layout must be in place)

## Technical Decisions

### Decision 1: Sidebar Visibility Strategy
**Options**:
1. CSS `display: none` when collapsed
2. Conditional rendering (unmount component)
3. CSS `visibility: hidden` with `position: absolute`

**Chosen**: Option 2 (Conditional rendering)
**Rationale**:
- Cleanest approach
- Frees up DOM resources
- Prevents any hidden overlaps
- Works well with React

### Decision 2: Plot Layout Structure
**Options**:
1. Keep horizontal split (column selector left, plot right)
2. Vertical stack (column selector top, plot bottom)
3. Tabbed interface (switch between selector and plot)

**Chosen**: Option 1 (Horizontal split with better spacing)
**Rationale**:
- Maintains current UX pattern
- Better use of wide screens
- Just needs spacing fixes, not complete redesign
- Add dimension selector on right side of column list

**Revised Structure**:
```
┌─────────────────────────────────────────────────────┐
│ [Dataset Header / Breadcrumbs]                      │
├──────────────┬──────────────────────────────────────┤
│              │  Plot Title                          │
│  Column      │  [Generate Plot] [Reset]             │
│  Selector    │                                       │
│              ├──────────────────────────────────────┤
│  ☑ col1      │                                       │
│  ☑ col2      │         Chart Area                    │
│  ☐ col3      │                                       │
│              │                                       │
│  [Dim: 012]  │                                       │
│              │                                       │
└──────────────┴──────────────────────────────────────┘
```

### Decision 3: Dimension Selection Data Model
**Options**:
1. Store as array of selected dimension indices per column
2. Store as bitmask for each column
3. Store as "all" or specific array

**Chosen**: Option 3 (Default "all", explicit array when filtered)
**Rationale**:
- Simple default behavior (plot all dimensions)
- Explicit control when needed
- Easy to serialize for persistence

**Data Structure**:
```typescript
interface ColumnDimensionSelection {
  [columnName: string]: 'all' | number[];
}

// Example:
{
  'joint_positions': 'all',        // Plot all 6 dimensions
  'velocities': [0, 1, 2],         // Plot only first 3 dimensions
  'forces': 'all'
}
```

## File Changes

### Files to Modify

1. **frontend/src/components/layout/ResponsiveSidebar.tsx**
   - Fix z-index layering
   - Implement conditional rendering on collapse

2. **frontend/src/components/ParquetDataVisualization.tsx**
   - Remove table view mode
   - Restructure plot layout
   - Integrate dimension selector

3. **frontend/src/components/ui/DataColumnSelector.tsx**
   - Add dimension selection UI (optional: could be new component)

4. **frontend/src/hooks/useColumnSelection.ts**
   - Extend to support dimension-level selection
   - Add getDimensionCount helper

5. **frontend/src/types/charts.ts**
   - Add ColumnDimensionSelection interface
   - Extend ColumnInfo to include dimension count

### New Files to Create

1. **frontend/src/components/ui/DimensionSelector.tsx**
   - Component for selecting dimensions within a column
   - Shows checkboxes for each dimension
   - Hidden until multi-dimensional column selected

2. **frontend/src/hooks/useDimensionSelection.ts**
   - Manage dimension selection state
   - Provide helpers for getting selected dimensions
   - Handle default "all" behavior

### Files to Delete

- None (removing code only, not files)

## Testing Strategy

### Unit Tests to Update

1. **ResponsiveSidebar.test.tsx**
   - Update tests for conditional rendering
   - Add z-index verification tests
   - Test collapse/expand transitions

2. **ParquetDataVisualization.test.tsx**
   - Remove table view tests
   - Add tests for new layout structure
   - Add dimension selection tests

3. **DataColumnSelector.test.tsx**
   - Add dimension selector integration tests

### New Unit Tests to Create

1. **DimensionSelector.test.tsx**
   - Test dimension checkbox rendering
   - Test dimension selection changes
   - Test "all" default behavior

2. **useDimensionSelection.test.ts**
   - Test state management
   - Test dimension filtering logic
   - Test persistence

### Manual Testing Checklist

- [ ] Sidebar doesn't overlap topbar at any breakpoint
- [ ] Sidebar completely hidden when collapsed
- [ ] Table view toggle removed from UI
- [ ] Plot controls don't overlap with chart
- [ ] Plot title doesn't overlap with controls
- [ ] Dimension selector appears when multi-dim column selected
- [ ] Dimension selection defaults to "all"
- [ ] Selected dimensions are correctly plotted
- [ ] Legend shows "column[dim]" format
- [ ] Layout works at 320px, 768px, 1024px, 1920px widths

## Success Criteria

### Sidebar (R001-R003)
- ✅ Sidebar z-index is below topbar z-index
- ✅ Sidebar DOM elements removed when collapsed
- ✅ No visual overlap with any UI elements
- ✅ Smooth show/hide transitions

### Table View Removal (R004-R006)
- ✅ No "Table" / "Plot" toggle in UI
- ✅ All table-related code removed
- ✅ Component simplified to plot-only
- ✅ No broken tests or imports

### Plot Layout (R007-R009)
- ✅ Plot title and controls have dedicated space
- ✅ No overlap at any viewport size (320px - 2560px)
- ✅ Responsive stacking on mobile
- ✅ Clean spacing and alignment

### Dimension Selection (R010-R013)
- ✅ Multi-dimensional columns identified automatically
- ✅ Dimension selector appears for multi-dim columns
- ✅ Default behavior: plot all dimensions
- ✅ User can select specific dimensions (e.g., 0, 2, 4)
- ✅ Plot shows only selected dimensions
- ✅ Legend shows "column[dim]" format

## Risks and Mitigation

### Risk 1: Breaking Existing Responsive Behavior
**Likelihood**: Medium
**Impact**: High
**Mitigation**:
- Test at all breakpoints after each change
- Keep responsive layout tests running
- Use CSS Grid/Flexbox for predictable behavior

### Risk 2: Dimension Selection Complexity
**Likelihood**: Medium
**Impact**: Medium
**Mitigation**:
- Start with simple checkbox implementation
- Handle edge cases (no dimensions, single dimension)
- Provide clear default behavior (all selected)

### Risk 3: Z-Index Conflicts with Other UI
**Likelihood**: Low
**Impact**: Medium
**Mitigation**:
- Document z-index hierarchy
- Use CSS custom properties for z-index values
- Test with all overlays (mobile nav, modals)

## Rollback Plan

If refactoring causes critical issues:

1. **Sidebar changes**: Revert ResponsiveSidebar.tsx to previous version
2. **Table view removal**: Restore table view code from git history
3. **Plot layout**: Revert ParquetDataVisualization.tsx layout changes
4. **Dimension selection**: Feature flag to disable dimension selector

Git commands:
```bash
# Revert specific file
git checkout HEAD~1 -- frontend/src/components/ParquetDataVisualization.tsx

# Revert entire refactoring commit
git revert <commit-hash>
```

## Timeline Estimate

| Phase | Tasks | Estimated Time | Dependencies |
|-------|-------|----------------|--------------|
| Phase 1 | R001-R003 | 2-3 hours | None |
| Phase 2 | R004-R006 | 1-2 hours | None |
| Phase 3 | R007-R009 | 3-4 hours | None |
| Phase 4 | R010-R013 | 4-6 hours | Phase 3 complete |
| **Total** | **13 tasks** | **10-15 hours** | - |

**Recommended Approach**: Execute phases sequentially, test after each phase.

## Next Steps

1. Review this refactoring plan with stakeholders
2. Confirm dimension selection requirements (which columns are multi-dimensional?)
3. Create feature branch: `refactor/ui-improvements`
4. Execute Phase 1 (sidebar fixes) first
5. Deploy to staging for testing after each phase

---

**Plan Status**: Ready for Review
**Approved By**: (pending)
**Implementation Start Date**: (pending)
