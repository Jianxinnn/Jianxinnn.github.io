type PenPortraitProps = {
  className?: string;
};

/**
 * Minimalist editorial pen-and-ink line-art portrait of Jianxin Tang.
 * Floats directly on the page canvas with zero frame or background box,
 * adapting stroke & hair fills gracefully across light and dark themes.
 */
export function PenPortrait({ className = "pen-portrait-svg" }: PenPortraitProps) {
  return (
    <svg
      aria-hidden="true"
      className={className}
      fill="none"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      viewBox="28 18 344 352"
      xmlns="http://www.w3.org/2000/svg"
    >
      {/* Organic short textured hair mass */}
      <path
        className="pen-portrait-hair"
        d="M128 153 C122 138 117 120 116 102 C115 90 117 79 122 70 C123 64 128 57 135 52 C139 46 147 41 156 38 C164 33 176 30 189 30 C199 28 212 29 224 33 C236 35 247 41 255 48 C263 54 268 64 271 75 C275 86 276 100 275 115 C275 126 273 135 271 144 L266 143 C266 126 264 111 259 99 C254 88 244 82 230 81 C215 80 203 83 196 87 C189 85 181 83 171 83 C155 83 143 88 137 98 C130 112 128 131 129 147 Z"
        strokeWidth="1.25"
      />

      {/* Crown texture flicks */}
      <path d="M135 52 C137 48 140 45 144 43" strokeWidth="1.55" />
      <path d="M161 36 C166 32 172 30 179 29.5" strokeWidth="1.45" />
      <path d="M204 30 C210 29 216 30 222 32" strokeWidth="1.45" />
      <path d="M244 41 C249 43 254 46 258 50" strokeWidth="1.45" />

      {/* Delicate directional hair flow lines */}
      <g className="pen-portrait-hair-lines" strokeWidth="1.2">
        <path d="M148 56 C168 45 194 42 222 47" />
        <path d="M138 72 C158 61 184 58 212 61" />
        <path d="M196 54 C218 52 238 56 254 66" />
        <path d="M214 68 C232 69 248 74 260 83" />
        <path d="M124 92 C124 106 125 118 127 130" opacity="0.58" strokeWidth="1.0" />
        <path d="M270 92 C271 106 271 118 269 130" opacity="0.58" strokeWidth="1.0" />
      </g>

      {/* Ears */}
      <path
        d="M129 162 C121 157 116 162 117 173 C119 187 124 202 133 210 C137 213 140 212 141 209"
        strokeWidth="1.65"
      />
      <path d="M123 170 C125 178 128 187 134 194" opacity="0.62" strokeWidth="1.05" />
      <path
        d="M267 149 C276 142 284 146 284 157 C284 172 279 188 271 197 C268 200 266 200 264 198"
        strokeWidth="1.65"
      />
      <path d="M278 155 C276 164 273 173 268 181" opacity="0.62" strokeWidth="1.05" />

      {/* Face contour */}
      <path
        d="M135 166 C137 192 142 218 152 238 C163 256 179 268 197 272 C214 275 232 268 246 254 C258 240 265 218 266 192 C267 176 267 162 266 150"
        strokeWidth="1.95"
      />

      {/* Calligraphic tapered eyebrows */}
      <path
        d="M141 153 C152 145 168 144 183 149.5 C184 150.5 183.5 152.2 182 152.4 C168 148.5 154 148.8 142 154.5 Z"
        fill="currentColor"
        stroke="none"
      />
      <path
        d="M208 147.5 C221 139.5 238 136 253 140.2 C254 141 253.5 142.4 252 142.5 C238 139.5 222 142.2 209 149.5 Z"
        fill="currentColor"
        stroke="none"
      />

      {/* Eyes */}
      <path d="M154 159.8 C161 156.4 171 156.6 178 159.5" opacity="0.5" strokeWidth="0.9" />
      <path d="M153 163.8 C161 159.4 171 159.4 180 163.2" strokeWidth="1.95" />
      <path d="M160 166.3 C166 166.8 172 166.1 176 164.8" opacity="0.5" strokeWidth="0.85" />
      <circle cx="166.5" cy="162.5" fill="currentColor" r="3.1" stroke="none" />
      <circle className="pen-portrait-glint" cx="165.4" cy="161.4" r="0.85" stroke="none" />

      <path d="M215 155.5 C222 150.8 231 150 239 152" opacity="0.5" strokeWidth="0.9" />
      <path d="M214 159.6 C221 153.8 231 153.2 241 155.3" strokeWidth="1.95" />
      <path d="M220 160 C227 159.6 233 158.6 237 157.4" opacity="0.5" strokeWidth="0.85" />
      <circle cx="228.5" cy="156" fill="currentColor" r="3.1" stroke="none" />
      <circle className="pen-portrait-glint" cx="227.4" cy="154.9" r="0.85" stroke="none" />

      {/* Wire-frame glasses */}
      <path
        d="M144 157 L179 154 C185 153.5 188 157 187.5 163 L186 179 C185 185 180 189 173 189.5 L153 191 C146 191.5 142 187.5 140.5 181 L137.5 166 C136.5 160.5 139 157.5 144 157 Z"
        strokeWidth="1.3"
      />
      <path
        d="M212 151 L247 144 C253 143 256.5 146 256 152 L255 168 C254.5 174 250 178.5 243 179.8 L222 183.5 C215 184.5 210.5 181 209 174.5 L206 160 C205 154.5 207 152 212 151 Z"
        strokeWidth="1.3"
      />
      <path d="M187.5 160 C193 155.8 200 155.2 206 158" strokeWidth="1.3" />
      <path d="M126 161 L137 163" strokeWidth="1.45" />
      <path d="M256 150 L274 144" strokeWidth="1.45" />

      {/* Minimalist nose */}
      <path d="M200 173 Q201.5 182 203 190" opacity="0.36" strokeWidth="0.9" />
      <path d="M186 202.5 C184.5 205.2 186.5 207.8 190.5 208.2" strokeWidth="1.4" />
      <path d="M196 208.6 C200.5 209.8 205 209 208.5 207.4" strokeWidth="1.4" />
      <path d="M213.5 205.8 C217 204.2 218.2 201.4 216.2 198.8" strokeWidth="1.4" />

      {/* Composed slight smile */}
      <path
        d="M178 231 C188 231.2 198 230.6 208 229.4 C218 228.2 226 226.4 233 224"
        strokeWidth="1.8"
      />
      <path
        d="M192 224.2 C196.5 222.6 200.5 222.8 204 223.8 C208 222.2 213 221.6 218 222.8"
        opacity="0.44"
        strokeWidth="0.9"
      />
      <path d="M193 239.2 C202 241.2 211 240.2 218 236.6" opacity="0.62" strokeWidth="1.15" />

      {/* Neck */}
      <path d="M155 245 C157 256 157 265 156 271" strokeWidth="1.8" />
      <path d="M255 241 C255 256 255 268 256 278" strokeWidth="1.8" />

      {/* Open dress-shirt collar */}
      <path
        d="M155 271 C154 276 155 280 158 283 C176 297 196 314 214 332 C222 339 228 343 234 345"
        strokeWidth="1.55"
      />
      <path d="M190 347 C198 339 205 334 212 331" opacity="0.66" strokeWidth="1.2" />
      <path d="M257 277 C259 299 254 322 234 345" strokeWidth="1.55" />
      <path d="M234 345 L231 359" opacity="0.66" strokeWidth="1.25" />
      <circle cx="215.5" cy="340" r="2.5" strokeWidth="1.2" />

      {/* Tailored blazer shoulders & notched lapels */}
      <path d="M148 275 C120 293 80 307 42 330" strokeWidth="1.9" />
      <path d="M148 275 L128 299 L137 315 L124 323 L156 358" strokeWidth="1.7" />
      <path d="M153 279 C165 307 177 333 187 358" strokeWidth="1.8" />

      <path d="M265 292 C298 304 328 317 356 335" strokeWidth="1.9" />
      <path d="M265 292 L291 312 L284 327 L296 336 L285 358" strokeWidth="1.7" />
      <path d="M262 287 C269 312 274 335 277 358" strokeWidth="1.8" />
    </svg>
  );
}
