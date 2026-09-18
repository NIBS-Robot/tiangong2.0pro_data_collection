import Image from 'next/image';

interface DatasetIconProps {
  className?: string;
  size?: number;
}

export default function DatasetIcon({ className = '', size = 20 }: DatasetIconProps) {
  return (
    <Image
      src="/dataset-icon.png"
      alt="Dataset"
      width={size}
      height={size}
      className={className}
    />
  );
}
