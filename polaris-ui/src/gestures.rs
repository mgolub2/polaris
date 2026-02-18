use eframe::egui::{self, Pos2, Vec2};
use std::time::Instant;

const SWIPE_THRESHOLD: f32 = 40.0;
const TAP_MAX_DURATION: f32 = 0.3;
const TAP_MAX_MOVEMENT: f32 = 10.0;
const LONG_PRESS_DURATION: f32 = 0.5;
const DRAWER_ZONE: f32 = 40.0;
const DRAWER_THRESHOLD: f32 = 60.0;

const MIN_ZOOM: f32 = 1.0;
const MAX_ZOOM: f32 = 8.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GesturePhase {
    Idle,
    Tracking,
    Swiping,
    Panning,
    Pinching,
    ControlsDrag,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GestureEvent {
    None,
    Tap,
    SwipeLeft,
    SwipeRight,
    LongPress,
    PinchUpdate { scale_delta: f32 },
    PanUpdate { delta: Vec2 },
    DrawerOpen,
    DrawerClose,
}

pub struct GestureState {
    phase: GesturePhase,
    touch_start: Option<Pos2>,
    touch_start_time: Option<Instant>,
    last_pos: Option<Pos2>,

    pub zoom_level: f32,
    pub pan_offset: Vec2,
    pub show_controls: bool,
    pub show_hud: bool,
}

impl GestureState {
    pub fn new() -> Self {
        Self {
            phase: GesturePhase::Idle,
            touch_start: None,
            touch_start_time: None,
            last_pos: None,

            zoom_level: 1.0,
            pan_offset: Vec2::ZERO,
            show_controls: false,
            show_hud: true,
        }
    }

    pub fn reset_zoom(&mut self) {
        self.zoom_level = 1.0;
        self.pan_offset = Vec2::ZERO;
    }

    /// Main gesture update — call once per frame with the viewport rect.
    /// Returns a `GestureEvent` describing what happened this frame.
    pub fn update(&mut self, ui: &egui::Ui, viewport_rect: egui::Rect) -> GestureEvent {
        // --- Pinch (multi-touch) ---
        let multi = ui.input(|i| i.multi_touch());
        if let Some(touch) = multi {
            if touch.num_touches >= 2 {
                self.phase = GesturePhase::Pinching;
                let scale_delta = touch.zoom_delta;
                self.zoom_level = (self.zoom_level * scale_delta).clamp(MIN_ZOOM, MAX_ZOOM);

                // Also apply translation from the pinch gesture
                self.pan_offset += touch.translation_delta;
                self.clamp_pan(viewport_rect);

                return GestureEvent::PinchUpdate { scale_delta };
            }
        }

        // If we were pinching but now have fewer than 2 touches, return to Idle
        if self.phase == GesturePhase::Pinching {
            if multi.is_none() || multi.is_some_and(|t| t.num_touches < 2) {
                self.phase = GesturePhase::Idle;
            }
            return GestureEvent::None;
        }

        // --- Single touch / drag via interact ---
        let id = ui.id().with("gesture_tracker");
        let response = ui.interact(viewport_rect, id, egui::Sense::click_and_drag());

        // Drag started
        if response.drag_started() {
            if let Some(pos) = response.interact_pointer_pos() {
                self.touch_start = Some(pos);
                self.touch_start_time = Some(Instant::now());
                self.last_pos = Some(pos);

                // Classify: starting from bottom drawer zone?
                let bottom_zone_top = viewport_rect.max.y - DRAWER_ZONE;
                if pos.y >= bottom_zone_top && !self.show_controls {
                    self.phase = GesturePhase::ControlsDrag;
                } else if self.show_controls {
                    // If controls drawer is showing, dragging down on it can close it
                    self.phase = GesturePhase::ControlsDrag;
                } else {
                    self.phase = GesturePhase::Tracking;
                }
            }
        }

        // Ongoing drag
        if response.dragged() {
            if let (Some(start), Some(current)) =
                (self.touch_start, response.interact_pointer_pos())
            {
                let delta_from_start = current - start;
                let dx = delta_from_start.x;
                let dy = delta_from_start.y;

                match self.phase {
                    GesturePhase::Tracking => {
                        // Check if this has become a swipe
                        if dx.abs() > SWIPE_THRESHOLD && dx.abs() > 2.0 * dy.abs() {
                            self.phase = GesturePhase::Swiping;
                        }
                        // Check if this has become a pan (only when zoomed in)
                        else if self.zoom_level > 1.0 {
                            let movement = (dx * dx + dy * dy).sqrt();
                            if movement > TAP_MAX_MOVEMENT {
                                self.phase = GesturePhase::Panning;
                            }
                        }
                    }
                    GesturePhase::Panning => {
                        // Apply pan delta
                        if let Some(last) = self.last_pos {
                            let frame_delta = current - last;
                            self.pan_offset += frame_delta;
                            self.clamp_pan(viewport_rect);
                        }
                        self.last_pos = Some(current);
                        return GestureEvent::PanUpdate {
                            delta: response.drag_delta(),
                        };
                    }
                    GesturePhase::ControlsDrag => {
                        // Nothing to do while dragging; we resolve on release
                    }
                    _ => {}
                }

                self.last_pos = Some(current);
            }
        }

        // Drag stopped / pointer released
        if response.drag_stopped() {
            let event = self.resolve_drag_end(viewport_rect);
            self.phase = GesturePhase::Idle;
            self.touch_start = None;
            self.touch_start_time = None;
            self.last_pos = None;
            return event;
        }

        // Handle a simple click (very short, no drag detected by egui)
        if response.clicked() {
            self.phase = GesturePhase::Idle;
            self.touch_start = None;
            self.touch_start_time = None;
            self.last_pos = None;
            self.show_hud = !self.show_hud;
            return GestureEvent::Tap;
        }

        GestureEvent::None
    }

    /// Classify the completed drag gesture and return the appropriate event.
    fn resolve_drag_end(&mut self, _viewport_rect: egui::Rect) -> GestureEvent {
        let start = match self.touch_start {
            Some(s) => s,
            None => return GestureEvent::None,
        };
        let end = match self.last_pos {
            Some(e) => e,
            None => return GestureEvent::None,
        };
        let elapsed = self
            .touch_start_time
            .map(|t| t.elapsed().as_secs_f32())
            .unwrap_or(0.0);

        let delta = end - start;
        let dx = delta.x;
        let dy = delta.y;
        let movement = (dx * dx + dy * dy).sqrt();

        match self.phase {
            GesturePhase::ControlsDrag => {
                // Swipe up from bottom => open drawer
                // dy is negative when swiping upward
                if -dy > DRAWER_THRESHOLD && !self.show_controls {
                    self.show_controls = true;
                    return GestureEvent::DrawerOpen;
                }
                // Swipe down on drawer => close drawer
                if dy > DRAWER_THRESHOLD && self.show_controls {
                    self.show_controls = false;
                    return GestureEvent::DrawerClose;
                }
                GestureEvent::None
            }
            GesturePhase::Swiping => {
                if dx.abs() > SWIPE_THRESHOLD && dx.abs() > 2.0 * dy.abs() {
                    if dx < 0.0 {
                        GestureEvent::SwipeLeft
                    } else {
                        GestureEvent::SwipeRight
                    }
                } else {
                    GestureEvent::None
                }
            }
            GesturePhase::Panning => {
                // Pan already applied during drag; nothing extra on release
                GestureEvent::None
            }
            GesturePhase::Tracking | GesturePhase::Idle => {
                // Short + small movement => tap
                if elapsed < TAP_MAX_DURATION && movement < TAP_MAX_MOVEMENT {
                    self.show_hud = !self.show_hud;
                    return GestureEvent::Tap;
                }
                // Long + small movement => long press
                if elapsed >= LONG_PRESS_DURATION && movement < TAP_MAX_MOVEMENT {
                    return GestureEvent::LongPress;
                }
                GestureEvent::None
            }
            _ => GestureEvent::None,
        }
    }

    /// Clamp pan offset so the viewport doesn't scroll beyond the zoomed image bounds.
    fn clamp_pan(&mut self, viewport_rect: egui::Rect) {
        if self.zoom_level <= 1.0 {
            self.pan_offset = Vec2::ZERO;
            return;
        }

        let vw = viewport_rect.width();
        let vh = viewport_rect.height();

        // The visible area at this zoom level is (vw/zoom, vh/zoom).
        // Max pan in each direction is half the overflow.
        let max_pan_x = (vw * (self.zoom_level - 1.0)) / 2.0;
        let max_pan_y = (vh * (self.zoom_level - 1.0)) / 2.0;

        self.pan_offset.x = self.pan_offset.x.clamp(-max_pan_x, max_pan_x);
        self.pan_offset.y = self.pan_offset.y.clamp(-max_pan_y, max_pan_y);
    }
}
