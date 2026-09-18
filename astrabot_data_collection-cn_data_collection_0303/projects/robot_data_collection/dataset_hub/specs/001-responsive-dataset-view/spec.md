# Feature Specification: Responsive Dataset View with Advanced Parquet Plotting

**Feature Branch**: `001-responsive-dataset-view`
**Created**: 2025-10-23
**Status**: Draft
**Input**: User description: "I need to improve the dataset view/edit page with the following change:
1. Side/top bars will be collapsed automatically to sccreen size (responseive design). Providing a "focused view" (only show the current episode if screen size are small.
2. More advanced parquet data plot. User will be able to zoomin the graph, choose what data are plotted, and view data in a more fine-grained manner."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Responsive Layout with Auto-Collapse (Priority: P1)

Users accessing the dataset view/edit page on small screens (mobile phones, tablets, or narrow browser windows) need the interface to automatically adapt by collapsing side/top navigation bars, providing a focused view that displays only the current episode without visual clutter.

**Why this priority**: Mobile and tablet usage is increasingly common in field work and remote dataset review. Users need to view and edit datasets on any device without losing functionality. This is foundational for accessibility and user adoption.

**Independent Test**: Can be fully tested by resizing the browser window or accessing the page on different devices (desktop, tablet, mobile) and verifying that navigation bars collapse/expand automatically, showing focused episode content on small screens.

**Acceptance Scenarios**:

1. **Given** a user opens the dataset view/edit page on a desktop (screen width e 1024px), **When** the page loads, **Then** side/top bars remain expanded showing full navigation and episode list
2. **Given** a user opens the dataset view/edit page on a tablet (screen width 768-1023px), **When** the page loads, **Then** side/top bars are automatically collapsed but can be expanded via toggle button
3. **Given** a user opens the dataset view/edit page on a mobile device (screen width < 768px), **When** the page loads, **Then** only the current episode content is displayed in focused view with all navigation bars collapsed
4. **Given** a user has the page open on desktop, **When** they resize the browser window to mobile size, **Then** the layout automatically adapts and collapses navigation bars without page reload
5. **Given** a user is viewing focused mode on mobile, **When** they tap the menu toggle button, **Then** collapsed navigation appears as an overlay without disrupting the episode view

---

### User Story 2 - Interactive Data Selection and Filtering (Priority: P2)

Users analyzing parquet data plots need the ability to select which data columns/fields to visualize, enabling them to focus on specific metrics relevant to their analysis task without visual clutter from irrelevant data series.

**Why this priority**: Dataset analysis often involves examining specific data fields (sensor readings, positions, velocities, etc.). Users need control over what they view to make meaningful comparisons and identify patterns efficiently.

**Independent Test**: Can be tested independently by opening a dataset with parquet data, verifying that a data selection interface appears, selecting/deselecting data fields, and confirming that only selected data series are plotted on the graph.

**Acceptance Scenarios**:

1. **Given** a user views a dataset episode with parquet data, **When** they open the data selection panel, **Then** they see a list of all available data columns with checkboxes
2. **Given** a user has selected specific data columns (e.g., "joint_position_1", "joint_velocity_2"), **When** they apply the selection, **Then** only the selected data series appear on the plot with distinct colors and labels
3. **Given** a user has multiple data fields selected, **When** they deselect one field, **Then** that data series is immediately removed from the plot without affecting other series
4. **Given** a user views a plot with selected data, **When** they hover over a data series in the legend, **Then** that series is highlighted on the plot for easy identification
5. **Given** a user has customized their data selection, **When** they navigate to a different episode, **Then** their data selection preferences persist for consistent analysis across episodes

---

### User Story 3 - Advanced Zoom and Pan Controls (Priority: P2)

Users examining parquet data plots need advanced zoom and pan capabilities to explore data at different time scales and magnifications, enabling them to identify fine-grained patterns, anomalies, and specific data points in dense datasets.

**Why this priority**: Robot datasets often contain high-frequency sensor data with thousands of data points. Users need to zoom into specific time windows to examine details (e.g., sudden velocity changes, specific action sequences) that are invisible at full timeline view.

**Independent Test**: Can be tested independently by opening a dataset with time-series parquet data, using zoom controls (mouse wheel, pinch gesture, zoom buttons) to magnify a time region, panning across the timeline, and verifying data point precision at different zoom levels.

**Acceptance Scenarios**:

1. **Given** a user views a parquet data plot, **When** they scroll the mouse wheel up over the plot area, **Then** the plot zooms in on the cursor position, showing finer time resolution
2. **Given** a user has zoomed into a specific time region, **When** they click and drag on the plot, **Then** they can pan horizontally to explore different time windows while maintaining zoom level
3. **Given** a user views a plot on a touch device, **When** they use pinch-to-zoom gestures, **Then** the plot zooms in/out smoothly with touch feedback
4. **Given** a user has zoomed into a dense data region, **When** they hover over data points, **Then** tooltips display precise values with timestamps for detailed inspection
5. **Given** a user has zoomed and panned to a specific region, **When** they click a "Reset Zoom" button, **Then** the plot returns to the full timeline view showing all data
6. **Given** a user zooms into a time window, **When** the zoom level changes, **Then** axis labels and tick marks automatically adjust to show appropriate time units (milliseconds, seconds, minutes)

---

### Edge Cases

- What happens when a dataset has hundreds of data columns available for plotting? (Need search/filter in data selection panel, grouped categories)
- How does the system handle extremely dense datasets (millions of data points) during zoom operations? (Data downsampling at different zoom levels for performance, progressive detail loading)
- What happens when a user rotates their mobile device from portrait to landscape? (Layout automatically re-adapts, maintaining user's current episode and zoom state)
- How does the focused view handle datasets with no episodes? (Display appropriate message, provide navigation back to dataset list)
- What happens when parquet data contains non-numeric fields (strings, booleans)? (Filter to only show plottable numeric fields, provide warning if no plottable data exists)
- How does zoom/pan behavior work when multiple data series have vastly different value ranges? (Auto-scale y-axis with option to lock axis ranges, separate y-axes for different scales)

## Requirements *(mandatory)*

### Functional Requirements

#### Responsive Layout

- **FR-001**: System MUST automatically detect user's screen size and apply appropriate layout breakpoints (mobile: <768px, tablet: 768-1023px, desktop: e1024px)
- **FR-002**: System MUST collapse side/top navigation bars automatically when screen width falls below tablet breakpoint (768px)
- **FR-003**: System MUST provide a "focused view" mode on mobile screens that displays only the current episode content without navigation elements visible by default
- **FR-004**: System MUST provide a toggle button/icon to expand collapsed navigation bars as an overlay on mobile and tablet views
- **FR-005**: System MUST maintain all navigation functionality (episode selection, dataset navigation) even when bars are collapsed through the toggle overlay
- **FR-006**: System MUST respond to window resize events in real-time, adapting layout without requiring page reload
- **FR-007**: System MUST preserve user's current episode context when transitioning between layout modes during resize

#### Data Selection

- **FR-008**: System MUST display all available parquet data columns in a selection interface when viewing an episode with parquet data
- **FR-009**: System MUST allow users to select/deselect individual data columns via checkboxes or similar selection controls
- **FR-010**: System MUST plot only the data columns selected by the user, with distinct visual styling (colors, line styles) for each series
- **FR-011**: System MUST provide a "Select All" and "Deselect All" option for bulk data column selection
- **FR-012**: System MUST persist user's data selection preferences when navigating between episodes within the same session
- **FR-013**: System MUST display a legend identifying each plotted data series with its column name and visual style
- **FR-014**: System MUST filter out non-numeric data columns from the selection interface, showing only plottable data fields
- **FR-015**: System MUST handle datasets with large numbers of columns (>50) by providing search/filter functionality in the data selection panel

#### Zoom and Pan

- **FR-016**: System MUST support mouse wheel zoom on the plot area, zooming in/out centered on the cursor position
- **FR-017**: System MUST support click-and-drag panning on the zoomed plot to navigate horizontally across the timeline
- **FR-018**: System MUST support touch gestures (pinch-to-zoom, two-finger pan) on touch-enabled devices
- **FR-019**: System MUST provide zoom in/out buttons for users without mouse wheel or touch capability
- **FR-020**: System MUST provide a "Reset Zoom" control to return plot to full timeline view
- **FR-021**: System MUST display axis labels and tick marks that automatically adjust to appropriate time/value units based on current zoom level
- **FR-022**: System MUST display tooltips on hover/touch showing precise data values and timestamps at the cursor position
- **FR-023**: System MUST maintain plot readability at all zoom levels by dynamically adjusting data point density (downsampling when necessary)
- **FR-024**: System MUST preserve user's zoom/pan state when toggling between data column selections

#### Performance and Usability

- **FR-025**: System MUST render plot updates (zoom, pan, data selection) within 500ms for datasets with up to 100,000 data points
- **FR-026**: System MUST display loading indicators when processing large datasets or complex zoom operations
- **FR-027**: System MUST provide visual feedback for all interactive controls (hover states, active states, disabled states)
- **FR-028**: System MUST handle datasets with no plottable data gracefully, displaying an informative message to the user

### Assumptions

- Users access the application through modern web browsers supporting responsive design features (CSS media queries, flexbox/grid, touch events)
- Parquet data files are already accessible and parsed by the backend; this feature focuses on visualization enhancements
- Screen size breakpoints follow industry-standard conventions (mobile: <768px, tablet: 768-1023px, desktop: e1024px)
- Data downsampling for performance is acceptable as long as visual trends and patterns remain accurate
- User's data selection preferences need only persist within a browser session, not across logins (session storage is sufficient)
- Touch gestures follow standard web conventions (pinch for zoom, two-finger drag for pan)

### Key Entities

- **Episode**: A single data collection session containing video, parquet data, and metadata; the primary unit users view and edit in focused mode
- **Parquet Data Column**: A named data field/series within the episode's parquet file (e.g., "joint_position_1", "velocity_x"); the selectable unit for plotting
- **Plot Viewport**: The visible region of the data plot defined by zoom level and pan position; represents the user's current data exploration context
- **Layout Mode**: The current responsive state (desktop/tablet/mobile) determining navigation bar visibility and focused view activation
- **Data Series**: A single plotted line/visualization representing one selected parquet data column with associated visual styling

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Users can successfully view and navigate dataset episodes on mobile devices (screen width <768px) with focused view, achieving 95% task completion rate for episode review
- **SC-002**: Page layout adapts to screen size changes (desktop ” tablet ” mobile) within 100ms without requiring manual refresh
- **SC-003**: Users can select and visualize specific data columns from datasets containing 20+ columns in under 30 seconds from opening the episode
- **SC-004**: Users can zoom into a specific time window representing 1% of the total timeline and identify individual data points with precise values
- **SC-005**: Plot rendering performance remains under 500ms response time for zoom/pan/selection operations on datasets with up to 100,000 data points
- **SC-006**: Mobile users report 40% improvement in dataset review efficiency due to focused view eliminating navigation clutter (user survey/feedback)
- **SC-007**: Users can successfully perform zoom, pan, and data selection operations on both desktop and touch devices with 90% success rate on first attempt
- **SC-008**: Zero layout breaks or overlapping UI elements across all tested screen sizes (320px mobile to 2560px desktop) in compatibility testing
