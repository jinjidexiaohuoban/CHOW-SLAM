# Complementary Overlap Window

The mapping thread builds its bundle-adjustment window from complementary
observations instead of relying on a single temporal source.

1. **Recent keyframes** preserve short-term pose continuity.
2. **Local overlap keyframes** are ranked by reprojection overlap with the
   current observation and supply strong geometric constraints.
3. **Historical keyframes** provide longer-term scene coverage and reduce map
   forgetting.

The default Replica setup uses an overlap window target size of 20. Candidate
selection is restricted by the current view's `max_drift` locality region. The
mapping thread then optimizes the selected keyframes and the current frame
together.

Keyframes are inserted periodically and can also be inserted when the tracking
loss indicates that an additional map constraint is useful. The same signal is
used to schedule additional BA passes subject to configured cooldowns and
per-cycle limits.

The relevant controls live in the `mapping` section of each base dataset YAML:

```yaml
overlap_window_size: 20
overlap_window_include_recent: true
overlap_window_recent_num: 2
overlap_window_mix_top_random: true
overlap_window_history_fixed_num: 2
use_tracking_loss_keyframe: true
use_tracking_loss_bundle_adjustment: true
```
