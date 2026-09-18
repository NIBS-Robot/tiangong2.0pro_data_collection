'use client';

import { forwardRef, useImperativeHandle, useRef, useEffect } from 'react';

interface NextVideoPlayerProps {
  src: string;
  className?: string;
  onLoadedData?: (video: HTMLVideoElement) => void;
  onTimeUpdate?: (video: HTMLVideoElement) => void;
  onEnded?: () => void;
}

export interface NextVideoPlayerRef {
  play: () => Promise<void>;
  pause: () => void;
  currentTime: number;
  duration: number;
  ended: boolean;
  setCurrentTime: (time: number) => void;
  videoElement: HTMLVideoElement | null;
}

const NextVideoPlayer = forwardRef<NextVideoPlayerRef, NextVideoPlayerProps>(
  ({ src, className, onLoadedData, onTimeUpdate, onEnded }, ref) => {
    const videoRef = useRef<HTMLVideoElement | null>(null);

    useImperativeHandle(ref, () => ({
      play: async () => {
        if (videoRef.current) {
          return videoRef.current.play();
        }
        return Promise.resolve();
      },
      pause: () => {
        if (videoRef.current) {
          videoRef.current.pause();
        }
      },
      get currentTime() {
        return videoRef.current?.currentTime || 0;
      },
      get duration() {
        return videoRef.current?.duration || 0;
      },
      get ended() {
        return videoRef.current?.ended || false;
      },
      setCurrentTime: (time: number) => {
        if (videoRef.current) {
          videoRef.current.currentTime = time;
        }
      },
      get videoElement() {
        return videoRef.current;
      }
    }));

    useEffect(() => {
      const videoElement = videoRef.current;
      if (!videoElement) return;

      const handleLoadedData = () => {
        if (onLoadedData) {
          onLoadedData(videoElement);
        }
      };

      const handleTimeUpdate = () => {
        if (onTimeUpdate) {
          onTimeUpdate(videoElement);
        }
      };

      const handleEnded = () => {
        if (onEnded) {
          onEnded();
        }
      };

      videoElement.addEventListener('loadeddata', handleLoadedData);
      videoElement.addEventListener('timeupdate', handleTimeUpdate);
      videoElement.addEventListener('ended', handleEnded);

      return () => {
        videoElement.removeEventListener('loadeddata', handleLoadedData);
        videoElement.removeEventListener('timeupdate', handleTimeUpdate);
        videoElement.removeEventListener('ended', handleEnded);
      };
    }, [onLoadedData, onTimeUpdate, onEnded]);

    return (
      <video
        ref={videoRef}
        src={src}
        className={className}
        controls={false}
        muted
        playsInline
        style={{ aspectRatio: 'auto' }}
      >
        <source src={src} type="video/mp4" />
      </video>
    );
  }
);

NextVideoPlayer.displayName = 'NextVideoPlayer';

export default NextVideoPlayer;
