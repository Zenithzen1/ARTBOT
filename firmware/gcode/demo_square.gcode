; ArtBot Demo — 150mm Test Square
; Use this to verify calibration: measure with a ruler, should be exactly 150mm
G21           ; mm units
G90           ; absolute positioning
M5            ; pen up
G4 P0.150     ; settle

; Move to starting position
G0 X50 Y50 F5000
M3 S90        ; pen down
G4 P0.150

; Draw square
G1 X200 Y50 F3000   ; right
G1 X200 Y200 F3000  ; down
G1 X50 Y200 F3000   ; left
G1 X50 Y50 F3000    ; up (close)

M5            ; pen up
G4 P0.150

; Return home
G0 X0 Y0 F5000
M2            ; done
